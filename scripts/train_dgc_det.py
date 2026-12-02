"""Training and checkpoint loading for the published DGC-Det / DEIMv2-N pair."""

import argparse
from copy import deepcopy
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = '1d2ca42171570c713e78fc6a766ec5104b7f4724'
COCO_SHA256 = '0de14388a703d86c95200589b32a4497b0b00dceb1d2d381c6a14fbd958856cb'


def install_upstream(path):
    path = Path(path).resolve()
    if not (path / 'train.py').is_file() or not (path / 'engine').is_dir():
        raise FileNotFoundError(f'Pass the DEIMv2 checkout at {UPSTREAM_COMMIT} via --deimv2.')
    sys.path.insert(0, str(path))
    sys.path.insert(0, str(REPO))
    return path


def make_config(settings, destination):
    from engine.core import YAMLConfig

    destination.write_text(json.dumps(settings), encoding='utf-8')
    return YAMLConfig(str(destination))


def load_model(deimv2, config, weights, device, deploy=False, deployed_state=False):
    install_upstream(deimv2)
    from engine.core import YAMLConfig

    cfg = YAMLConfig(str(config), use_amp=False)
    if cfg.yaml_cfg['criterion'] != 'DEIMCriterion':
        from dgc_det import install

        install()
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    model = cfg.model.float().eval()
    state = torch.load(weights, map_location='cpu', weights_only=True)
    if deployed_state:
        model.deploy()
        model.load_state_dict(state, strict=True)
    else:
        if not isinstance(state.get('ema'), dict) or 'module' not in state['ema']:
            raise ValueError('Pass the validation-selected EMA checkpoint or use --deployed-state.')
        model.load_state_dict(state['ema']['module'], strict=True)
        if deploy:
            model.deploy()
    return model.to(device).eval(), cfg.postprocessor.to(device).eval()


def initialize(settings, weights, seed, output):
    """Share pretrained tensors and target class heads by stride semantics."""

    from safetensors.torch import load_file

    if hashlib.sha256(Path(weights).read_bytes()).hexdigest() != COCO_SHA256:
        raise ValueError('Expected the pinned author-released COCO safetensors file.')
    official = load_file(str(weights))
    for key in ('up', 'reg_scale'):
        official.setdefault(f'decoder.{key}', official[f'decoder.decoder.{key}'])

    with TemporaryDirectory() as scratch:
        f = Path(scratch)
        standard = deepcopy(settings)
        standard['criterion'] = 'DEIMCriterion'
        standard['HGNetv2']['return_idx'] = [2, 3]
        standard['HybridEncoder'].update(in_channels=[512, 1024], feat_strides=[16, 32],
                                         use_encoder_idx=[1])
        torch.manual_seed(seed)
        base = make_config(standard, f/'base.yml').model.state_dict()
        for key in ('decoder.up', 'decoder.reg_scale'):
            torch.testing.assert_close(official[key], base[key], atol=0, rtol=0)
        compatible = {k:v for k,v in official.items() if k in base and v.shape==base[k].shape}
        new_heads = base.keys() - compatible.keys()
        if not new_heads or not all('score_head' in k or k.endswith('denoising_class_embed.weight')
                                    for k in new_heads):
            raise ValueError('Unexpected unmapped tensors. Check the DEIMv2 revision and configuration.')
        base.update(compatible)
        if settings['criterion'] == 'DEIMCriterion':
            torch.save({'model':base}, output)
            return

        # Recreate the initial fine-path tensors with the frozen RNG order.
        # This temporary stock module is used to allocate tensors, never trained.
        proposed = deepcopy(settings)
        proposed['DEIMTransformer'].update(feat_channels=[128]*3, feat_strides=[8,16,32],
                                           num_levels=3, num_points=[6]*3)
        torch.manual_seed(seed)
        scaffold = make_config(proposed, f/'fine_rng.yml').model
        state3 = scaffold.state_dict()
        from dgc_det.pooled_correlation_fusion import PooledLocalCorrelation
        from engine.deim.hybrid_encoder import HybridEncoder

        torch.manual_seed(seed)
        # Assume the same build order as upstream DEIM (backbone → encoder → decoder).
        # Capture the encoder-boundary RNG while the standard 3-scale constructor runs.
        encoder_init = HybridEncoder.__init__
        projected = {}

        def capture(encoder, *args, **kwargs):
            encoder_init(encoder, *args, **kwargs)
            with torch.random.fork_rng(devices=[]):
                projected.update(PooledLocalCorrelation(encoder.hidden_dim).state_dict())

        HybridEncoder.__init__ = capture
        try:
            make_config(proposed, f/'fine_rng.yml').model
        finally:
            HybridEncoder.__init__ = encoder_init
        del scaffold

        from dgc_det import install
        install()
        torch.manual_seed(seed)
        model = make_config(settings, f/'full.yml').model
        state = model.state_dict()
        used = set()
        for key, tensor in state.items():
            source = key
            if '.fine_gate.' in key or key.startswith('encoder.decoder_feedback'):
                continue
            if '.fine_attention.' in key:
                if key.endswith('num_points_scale'):
                    continue
                old = state3[key.replace('.fine_attention.', '.')]
                heads = model.decoder.nhead
                source_tensor = old.reshape(heads,-1,*tensor.shape[1:])[:, :tensor.shape[0]//heads]
                state[key] = source_tensor.reshape_as(tensor).clone()
                continue
            if key.startswith('encoder.local_match.'):
                state[key] = projected[key.removeprefix('encoder.local_match.')]
                continue
            if key.startswith(('encoder.input_proj.0.', 'encoder.fpn_blocks.1.', 'encoder.lateral_convs.1.')):
                state[key] = state3[key]
                continue
            if key.startswith('encoder.input_proj.'):
                i=int(key.split('.')[2])
                source=key.replace(f'input_proj.{i}.',f'input_proj.{i-1}.',1)
            state[key]=base[source]
            used.add(source)
        assert used == set(base)
        model.load_state_dict(state,strict=True)
        torch.save({'model':state}, output)


def paired_runtime(seed):
    if sys.platform.startswith('linux'):
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        limit = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
        if soft < limit:
            resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    from engine.data.dataloader import DataLoader
    from engine.misc import dist_utils
    import engine.solver.det_solver as solver

    set_seed=dist_utils.setup_seed
    original_init=DataLoader.__init__
    signature=inspect.signature(original_init)
    old_stats=solver.stats

    def seed_runtime(value,deterministic=False):
        set_seed(value,deterministic=True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        torch.use_deterministic_algorithms(True,warn_only=True)

    def init(loader,*args,**kwargs):
        bound=signature.bind_partial(loader,*args,**kwargs)
        ann=Path(getattr(bound.arguments.get('dataset'),'ann_file','')).stem
        offset={'instances_train':10000,'instances_test':30000}.get(ann,20000)
        if bound.arguments.get('generator') is None:
            bound.arguments['generator']=torch.Generator().manual_seed(seed+int(os.getenv('RANK','0'))+offset)
        if bound.arguments.get('worker_init_fn') is None:
            bound.arguments['worker_init_fn']=seed_worker
        original_init(*bound.args,**bound.kwargs)

    def stats(*args,**kwargs):
        devices=[torch.cuda.current_device()] if torch.cuda.is_initialized() else []
        with torch.random.fork_rng(devices=devices):
            return old_stats(*args,**kwargs)

    DataLoader.__init__=init
    dist_utils.setup_seed=seed_runtime
    solver.stats=stats


def seed_worker(worker_id):
    seed=torch.initial_seed()%2**32
    random.seed(seed)
    np.random.seed(seed)


def validate_splits(settings, config):
    dataset=config.stem.removeprefix('dgc_det_').removeprefix('deimv2_n_baseline_')
    for loader,split in (('train','train'),('val','valid'),('test','test')):
        data=settings[f'{loader}_dataloader']['dataset']
        path=Path(data['ann_file'])
        images=json.loads(path.read_text(encoding='utf-8'))['images']
        names=[x['file_name'] for x in sorted(images, key=lambda item:item['id'])]
        published=(REPO/'data'/'splits'/f'{dataset}_{split}.txt').read_text(encoding='utf-8').splitlines()
        if names!=published or len({x['id'] for x in images})!=len(names):
            raise ValueError(f'COCO manifest does not match the published {split} filenames in image ID order.')
        folder=Path(data['img_folder'])
        if any(not (folder/n).is_file() for n in names):
            raise FileNotFoundError(f'Images are missing from {folder}.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deimv2', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--coco-weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', choices=(0,1,2), type=int, default=0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--init-only', action='store_true')
    args=parser.parse_args()

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    install_upstream(args.deimv2)
    settings=yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if not args.init_only:
        validate_splits(settings,args.config)
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    initial=args.output/'initial.pth'
    initialize(settings,args.coco_weights,args.seed,initial)
    if args.init_only:
        return
    paired_runtime(args.seed)
    from engine.core import YAMLConfig
    from engine.misc import dist_utils
    from engine.solver import TASKS

    # Mirrors upstream train.main; retain its VALID evaluation and EMA selection.
    dist_utils.setup_distributed(0,'builtin',seed=args.seed)
    try:
        cfg=YAMLConfig(str(args.config),device=args.device,tuning=str(initial),
                       output_dir=str(args.output),use_amp=False)
        TASKS[cfg.yaml_cfg['task']](cfg).fit()
    finally:
        dist_utils.cleanup()


if __name__=='__main__':
    main()
