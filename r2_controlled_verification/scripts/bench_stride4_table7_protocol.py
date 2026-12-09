import io, json, math, statistics, sys, time
import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(os.environ.get('DGC_R2_ARCHIVE', 'runs/r2_archive')).expanduser().resolve()
os.environ['DGC_R2_ARCHIVE'] = str(ROOT)
R2 = ROOT / 'r2_reviewer_controls_chv_seed0_100e_20261208'
DEPLOY_DIR = ROOT / 'final_lowpass_chv_deployment_20261115'
MAIN = ROOT / 'final_lowpass_main_multiseed_100e_20261115'
sys.path.insert(0, str(DEPLOY_DIR))
from run_dfine_n_hm_v6_chvg import CODE, PATCH
sys.path[:0] = [str(CODE), str(PATCH), str(MAIN), str(R2)]

plan = json.loads((DEPLOY_DIR / 'plan.json').read_text())
frame_paths = plan['chv_final']['frames']
assert len(frame_paths) == 24 and all(Path(p).is_file() for p in frame_paths)

frames = []
for p in frame_paths:
    with Image.open(p) as im:
        frames.append(im.convert('RGB'))

def grid_flops(input_shape, grid_shape, interpolation_mode, padding_mode, align_corners, out_shape=None, **kwargs):
    assert interpolation_mode == 0
    return 7 * math.prod(out_shape)

def run_one(name, cfg_path, ckpt_path=None):
    from engine.core import YAMLConfig
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = YAMLConfig(str(cfg_path), use_amp=False)
    if 'HGNetv2' in cfg.yaml_cfg:
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    model = cfg.model.float().eval()
    if ckpt_path is not None:
        st = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(st['ema']['module'], strict=True)
        del st
    model = model.deploy().cuda().eval()
    post = cfg.postprocessor.cuda().eval()

    params = sum(p.numel() for p in model.parameters())
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu().float() for k, v in model.state_dict().items()}, buf)
    size_mb = buf.tell() / (2 ** 20)

    def predict(frame):
        arr = np.asarray(frame.resize((640, 640), Image.Resampling.BILINEAR))
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0).cuda().float() / 255
        size = torch.tensor([[frame.width, frame.height]], device=x.device)
        return {k: v.cpu() for k, v in post(model(x), size)[0].items()}

    with torch.inference_mode():
        for frame in frames[:8]:
            predict(frame)
        times = []
        for _ in range(3):
            for frame in frames:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                predict(frame)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000)

    x = torch.randn(1, 3, 640, 640, device='cuda')
    torch.backends.mha.set_fastpath_enabled(False)
    with torch.no_grad():
        with FlopCounterMode(display=False, custom_mapping={torch.ops.aten.grid_sampler_2d: grid_flops}) as counter:
            model(x)
        torch.cuda.synchronize()
    flops_by_op = {str(op): int(c) for op, c in counter.get_flop_counts()['Global'].items()}
    total_flops = int(counter.get_total_flops())
    mean_ms = statistics.mean(times)
    median_ms = statistics.median(times)
    p95_ms = float(np.percentile(times, 95))
    fps = 1000.0 / mean_ms
    res = dict(
        name=name, params_deploy=params, params_m=round(params / 1e6, 4),
        size_mb=round(size_mb, 4), flops=total_flops, gflops=round(total_flops / 1e9, 4),
        flops_by_operator=flops_by_op,
        mean_ms=round(mean_ms, 4), median_ms=round(median_ms, 4), p95_ms=round(p95_ms, 4),
        fps=round(fps, 3), gpu=torch.cuda.get_device_name(0),
        torch_version=torch.__version__, cuda=torch.version.cuda,
    )
    print('RESULT', name, json.dumps({k: v for k, v in res.items() if k != 'flops_by_operator'}), flush=True)
    return res

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'stride8':
        from coarse_queries_fine_decoder import install
        install()
        res = run_one('dgc_det_stride8',
                      ROOT / 'chv_decoder_antialias_feedback_seed0_100e_20261115/fine_decoder/train.yml',
                      ROOT / 'chv_decoder_antialias_feedback_seed0_100e_20261115/fine_decoder/run/best_stg1.pth')
    elif mode == 'stride4':
        import run_r2_controls as r2
        r2.install_arm('stride4_c4')
        res = run_one('stride4_c4', R2 / 'stride4_c4/train.yml', None)
    out = R2 / f'table7_protocol_{mode}.json'
    out.write_text(json.dumps(res, indent=2))
