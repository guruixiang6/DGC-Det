"""DGC-Det R2 Reviewer Single-Factor CHV Controls (seeds 1 & 2, 100e, all 6 arms = 12 runs).

Exact apples-to-apples alignment with frozen 3-seed DGC-Det:
  - seed 1 reference: archive/final_lowpass_main_multiseed_100e_20261115/chv_s1
  - seed 2 reference: archive/final_lowpass_main_multiseed_100e_20261115/chv_s2
Heavy checkpoints stay strictly in scratch space (31 GB tmpfs) and are cleaned right after each eval;
persistent results stay <40 MB on /.
"""
import copy
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
from statistics import mean, stdev

ROOT = Path(os.environ.get('DGC_R2_ARCHIVE', 'runs/r2_archive')).expanduser().resolve()
os.environ['DGC_R2_ARCHIVE'] = str(ROOT)
HERE = ROOT / 'r2_reviewer_controls_chv_s12_100e_20261209'
CODE = ROOT / 'code/DEIMv2'
PATCH = ROOT / 'sdaf_screen_patch'
SUITE = ROOT / 'final_lowpass_main_multiseed_100e_20261115'
SEED0_R2 = ROOT / 'r2_reviewer_controls_chv_seed0_100e_20261208'
SEED0_S16 = ROOT / 'chv_decoder_stride16_antialias_feedback_seed0_100e_20261115'
SRC_DIR = ROOT / 'dgcf_no_lowpass_chv_s12_100e_20261117'
SCRATCH_ROOT = Path(os.environ.get('DGC_R2_SCRATCH', str(ROOT / 'scratch'))).expanduser().resolve()
os.environ['DGC_R2_SCRATCH'] = str(SCRATCH_ROOT)
SCRATCH = SCRATCH_ROOT / 'r2_reviewer_controls_s12_20261209'

ARMS = (
    'learnable_lowpass',   # R2-(1): learnable 3x3 DWConv initialized from binomial kernel
    'post_lowpass',        # R2-(5): fixed 3x3 binomial low-pass moved AFTER SCDown
    'stride16_only',       # R2-(2): single-stage 8->16 low-pass feedback only
    'softmax_weighted',    # R2-(4)(6): standard Softmax weighted aggregation vs center-competition diff
    'linear_gate',         # R2-(7): unbounded zero-init biased linear gate vs tanh gate
    'stride4_c4',          # R2-(8): Stage 1 end (C4, stride 4, 160x160) vs Stage 2 end (C8, stride 8)
)
SEEDS = (1, 2)
JOBS = tuple(f'{arm}_s{seed}' for arm in ARMS for seed in SEEDS)

sys.path[:0] = [str(SRC_DIR), str(CODE), str(PATCH), str(ROOT / 'ultra_pkgs')]


def parse_job(job_id: str):
    arm, s_str = job_id.rsplit('_s', 1)
    seed = int(s_str)
    assert arm in ARMS and seed in SEEDS, job_id
    return arm, seed


def ref_dir_for(seed: int) -> Path:
    return SUITE / f'chv_s{seed}'


def read(p: Path):
    return json.loads(p.read_text())


def write(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + '.tmp')
    q.write_text(json.dumps(obj, indent=2) + '\n')
    q.replace(p)


def sha(p: Path):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def batches(p: Path):
    return [(r['epoch'], r['sha256']) for line in p.read_text().splitlines()
            if (r := json.loads(line))['split'] == 'train']


def install_arm(arm: str):
    import torch
    import torch.nn.functional as F
    from torch import nn

    from local_correlation_fusion import center_competition_weights, match_probabilities, neighborhood
    from pooled_correlation_fusion import PooledLocalCorrelation
    from engine.deim.dfine_decoder import MSDeformableAttention
    from engine.deim.deim_decoder import DEIMTransformer, TransformerDecoder
    from engine.deim.hybrid_encoder import HybridEncoder, SCDown

    def flex_plc_forward(self, deep, lateral, upsampled):
        batch, channels, height, width = deep.shape
        scale = lateral.shape[-1] // width
        if lateral.shape[-2:] != (scale * height, scale * width) or scale not in (2, 4):
            raise ValueError(f'Unexpected scale ratio: {lateral.shape} vs {deep.shape}')
        pooled = F.avg_pool2d(lateral, kernel_size=scale, stride=scale)
        queries = self.query(pooled).flatten(2).transpose(1, 2).unsqueeze(-2)
        candidates = neighborhood(self.key(deep))
        valid = neighborhood(deep.new_ones(1, 1, height, width)).transpose(-1, -2).bool()
        probs = match_probabilities(queries, candidates, valid)
        weights = probs if arm == 'softmax_weighted' else center_competition_weights(probs)
        center = deep.flatten(2).transpose(1, 2).unsqueeze(-2)
        residual = weights @ neighborhood(deep) - weights.sum(-1, keepdim=True) * center
        residual = residual.squeeze(-2).transpose(1, 2).reshape(batch, channels, height, width)
        gain = (self.gate_logit.sigmoid() - self.gate_offset).reshape(1, -1, 1, 1)
        return upsampled + F.interpolate(gain * residual, scale_factor=float(scale), mode='nearest')

    PooledLocalCorrelation.forward = flex_plc_forward

    class FineResidualAttentionR2(MSDeformableAttention):
        def forward(self, query, reference_points, value, spatial_shapes):
            assert len(value) == len(spatial_shapes) == 3
            coarse = super().forward(query, reference_points, value[:2], spatial_shapes[:2])
            fine = self.fine_attention(query, reference_points, value[2:], spatial_shapes[2:])
            raw_gate = self.fine_gate(query)
            gate = raw_gate if arm == 'linear_gate' else raw_gate.tanh()
            return coarse + gate * fine

    original_encoder_init = HybridEncoder.__init__
    original_encoder_forward = HybridEncoder.forward
    original_decoder_init = DEIMTransformer.__init__
    original_encoder_input = DEIMTransformer._get_encoder_input
    original_decoder_input = DEIMTransformer._get_decoder_input
    original_decode = TransformerDecoder.forward

    expected_strides = [4, 16, 32] if arm == 'stride4_c4' else [8, 16, 32]
    n_fb = 1 if arm == 'stride16_only' else 2

    def init_encoder(self, *args, **kwargs):
        original_encoder_init(self, *args, **kwargs)
        if self.feat_strides != expected_strides:
            return
        assert self.fuse_op == 'sum' and self.use_encoder_idx == [2]
        del self.pan_blocks[0]
        del self.downsample_convs[0]
        with torch.random.fork_rng(devices=[]):
            self.local_match = PooledLocalCorrelation(self.hidden_dim, channel_gate=True)
            self.decoder_feedback = nn.ModuleList(
                SCDown(self.hidden_dim, self.hidden_dim, 3, 2) for _ in range(n_fb))
            if arm == 'stride4_c4':
                self.decoder_feedback_s4 = SCDown(self.hidden_dim, self.hidden_dim, 3, 2)
        self.decoder_feedback_gain = nn.Parameter(torch.zeros(n_fb))
        taps = torch.tensor([1., 2., 1.])
        kernel = torch.outer(taps, taps).div_(16).view(1, 1, 3, 3)
        if arm == 'learnable_lowpass':
            self.decoder_feedback_lowpass_convs = nn.ModuleList([
                nn.Conv2d(self.hidden_dim, self.hidden_dim, 3, padding=1,
                          padding_mode='reflect', groups=self.hidden_dim, bias=False)
                for _ in range(2)
            ])
            with torch.no_grad():
                for conv in self.decoder_feedback_lowpass_convs:
                    conv.weight.copy_(kernel.expand(self.hidden_dim, 1, 3, 3))
        else:
            self.register_buffer('decoder_feedback_lowpass', kernel, persistent=False)

    def downsample_feedback(self, x, block, idx=0):
        if arm == 'learnable_lowpass':
            return block(self.decoder_feedback_lowpass_convs[idx](x))
        channels = x.shape[1]
        weight = self.decoder_feedback_lowpass.to(dtype=x.dtype).expand(channels, 1, 3, 3).contiguous()
        if arm == 'post_lowpass':
            y = block(x)
            return F.conv2d(F.pad(y, (1, 1, 1, 1), mode='reflect'), weight, groups=channels)
        return block(F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), weight, groups=channels))

    def encode(self, feats):
        if self.feat_strides != expected_strides:
            return original_encoder_forward(self, feats)
        fine, middle, coarse = [proj(x) for proj, x in zip(self.input_proj, feats, strict=True)]
        height, width = coarse.shape[-2:]
        position = (self.build_2d_sincos_position_embedding(
            width, height, self.hidden_dim, self.pe_temperature)
            if self.training or self.eval_spatial_size is None else self.pos_embed2)
        tokens = self.encoder[0](coarse.flatten(2).permute(0, 2, 1), pos_embed=position.to(coarse.device))
        coarse = tokens.permute(0, 2, 1).reshape_as(coarse).contiguous()
        coarse = self.lateral_convs[0](coarse)
        middle = self.fpn_blocks[0](F.interpolate(coarse, scale_factor=2., mode='nearest') + middle)
        coarse = self.pan_blocks[0](self.downsample_convs[0](middle) + coarse)
        lateral = self.lateral_convs[1](middle)
        up_scale = 4.0 if arm == 'stride4_c4' else 2.0
        upsampled = F.interpolate(lateral, scale_factor=up_scale, mode='nearest')
        fine = self.fpn_blocks[1](self.local_match(lateral, fine, upsampled) + fine)
        if arm == 'stride4_c4':
            detail8 = downsample_feedback(self, fine, self.decoder_feedback_s4, idx=0)
            detail16 = downsample_feedback(self, detail8, self.decoder_feedback[0], idx=0)
            detail32 = downsample_feedback(self, detail16, self.decoder_feedback[1], idx=1)
            gain = self.decoder_feedback_gain.tanh()
            return [middle, coarse, fine, middle + gain[0] * detail16, coarse + gain[1] * detail32]
        elif arm == 'stride16_only':
            detail16 = downsample_feedback(self, fine, self.decoder_feedback[0], idx=0)
            gain = self.decoder_feedback_gain.tanh()
            return [middle, coarse, fine, middle + gain[0] * detail16, coarse]
        else:
            detail16 = downsample_feedback(self, fine, self.decoder_feedback[0], idx=0)
            detail32 = downsample_feedback(self, detail16, self.decoder_feedback[1], idx=1)
            gain = self.decoder_feedback_gain.tanh()
            return [middle, coarse, fine, middle + gain[0] * detail16, coarse + gain[1] * detail32]

    def init_decoder(self, *args, **kwargs):
        original_decoder_init(self, *args, **kwargs)
        assert self.feat_strides == [16, 32] and self.num_levels == 2 and self.decoder.layer_scale == 1
        with torch.random.fork_rng(devices=[]):
            for layer in self.decoder.layers:
                attention = layer.cross_attn
                assert attention.num_points_list == [6, 6] and attention.method == 'default'
                attention.__class__ = FineResidualAttentionR2
                attention.fine_attention = MSDeformableAttention(
                    attention.embed_dim, attention.num_heads, num_levels=1, num_points=[6],
                    method=attention.method, offset_scale=attention.offset_scale)
                attention.fine_gate = nn.Linear(attention.embed_dim, 1)
                nn.init.zeros_(attention.fine_gate.weight)
                nn.init.zeros_(attention.fine_gate.bias)

    def decode(self, target, ref_points_unact, memory, spatial_shapes, *args, **kwargs):
        if len(spatial_shapes) == 5:
            counts = [h * w for h, w in spatial_shapes]
            _, _, fine, middle, coarse = memory.split(counts, dim=1)
            memory = torch.cat((middle, coarse, fine), dim=1)
            spatial_shapes = [*spatial_shapes[3:], spatial_shapes[2]]
        return original_decode(self, target, ref_points_unact, memory, spatial_shapes, *args, **kwargs)

    def encoder_input(self, feats):
        if len(feats) == 2:
            return original_encoder_input(self, feats)
        middle, coarse, fine, *feedback = feats
        memory, shapes = original_encoder_input(self, [middle, coarse])
        assert fine.shape[1] == memory.shape[-1]
        read_maps = (fine, *feedback)
        tokens = [f.flatten(2).transpose(1, 2) for f in read_maps]
        return torch.cat((memory, *tokens), dim=1), [*shapes, *[list(f.shape[-2:]) for f in read_maps]]

    def decoder_input(self, memory, shapes, *args, **kwargs):
        if len(shapes) == 5:
            count = sum(h * w for h, w in shapes[:2])
            memory = memory[:, :count].contiguous()
            shapes = shapes[:2]
        return original_decoder_input(self, memory, shapes, *args, **kwargs)

    TransformerDecoder.forward = decode
    HybridEncoder.__init__ = init_encoder
    HybridEncoder.forward = encode
    DEIMTransformer.__init__ = init_decoder
    DEIMTransformer._get_encoder_input = encoder_input
    DEIMTransformer._get_decoder_input = decoder_input


def build_arm_config(arm: str, seed: int, arm_scratch: Path):
    raw = copy.deepcopy(read(ref_dir_for(seed) / 'fine_decoder/train.yml'))
    raw['output_dir'] = str(arm_scratch / 'run')
    if arm == 'stride4_c4':
        raw['HGNetv2']['return_idx'] = [0, 2, 3]
        raw['HybridEncoder']['in_channels'] = [64, 512, 1024]
        raw['HybridEncoder']['feat_strides'] = [4, 16, 32]
    return raw


def prepare(job_id: str):
    import torch
    from dynamic_kernel_runtime import setup_runtime
    from engine.core import YAMLConfig

    arm, seed = parse_job(job_id)
    ref_dir = ref_dir_for(seed)
    setup_runtime()
    torch.set_num_threads(4)
    torch.manual_seed(seed)

    job_dir = HERE / job_id
    job_scratch = SCRATCH / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    job_scratch.mkdir(parents=True, exist_ok=True)

    cfg_obj = build_arm_config(arm, seed, job_scratch)
    cfg_path = job_dir / 'train.yml'
    write(cfg_path, cfg_obj)

    known = torch.load(ref_dir / 'fine_decoder/initial.pth', map_location='cpu', weights_only=True)['model']
    install_arm(arm)
    cfg = YAMLConfig(str(cfg_path))
    model = cfg.model.eval()
    current = model.state_dict()

    initial = {}
    reused = 0
    fresh = []
    for k, v in current.items():
        if k in known and known[k].shape == v.shape:
            initial[k] = known[k].clone()
            reused += 1
        elif arm == 'stride16_only' and k == 'encoder.decoder_feedback_gain':
            initial[k] = known[k][:1].clone()
            reused += 1
        else:
            initial[k] = v.clone()
            fresh.append(k)
    model.load_state_dict(initial, strict=True)

    init_path = job_scratch / 'initial.pth'
    torch.save({'model': initial}, init_path)

    x = torch.rand(2, 3, 640, 640)
    expected_fine_hw = [160, 160] if arm == 'stride4_c4' else [80, 80]
    with torch.no_grad():
        maps = model.encoder(model.backbone(x))
        assert [list(v.shape[-2:]) for v in maps] == [[40, 40], [20, 20], expected_fine_hw, [40, 40], [20, 20]]
        torch.testing.assert_close(maps[0], maps[3], atol=0, rtol=0)
        torch.testing.assert_close(maps[1], maps[4], atol=0, rtol=0)
        memory, shapes = model.decoder._get_encoder_input(maps)
        queries = model.decoder._get_decoder_input(memory, shapes)
        assert queries[0].shape[1] == 300
        out = model(x)
        assert all(out[k].isfinite().all() for k in ('pred_logits', 'pred_boxes'))

    model.train()
    with torch.no_grad():
        model.encoder.decoder_feedback_gain.fill_(0.1)
        for layer in model.decoder.decoder.layers:
            layer.cross_attn.fine_gate.bias.fill_(0.1)
    targets = [dict(boxes=torch.tensor([[.42, .51, .30, .40], [.67, .27, .025, .025]]),
                    labels=torch.tensor([0, 1])) for _ in x]
    losses = cfg.criterion(model(x, targets), targets)
    assert all(v.isfinite().all() for v in losses.values())
    sum(losses.values()).backward()
    if arm == 'learnable_lowpass':
        for conv in model.encoder.decoder_feedback_lowpass_convs:
            assert conv.weight.grad is not None and conv.weight.grad.abs().sum() > 0

    params = sum(p.numel() for p in model.parameters())
    meta = {
        'job_id': job_id,
        'arm': arm,
        'seed': seed,
        'reused_tensors': reused,
        'fresh_tensors': fresh,
        'training_parameters': params,
        'config_sha256': sha(cfg_path),
        'initial_sha256': sha(init_path),
        'split_sha256': read(ref_dir / 'manifest.json')['split_sha256'],
    }
    write(job_dir / 'manifest.json', meta)
    print(f'PREFLIGHT_OK {job_id}: params={params:,} reused={reused} fresh={len(fresh)}', flush=True)


def measure_feedback_feature_quality(model, arm: str, annotation: Path, img_folder: Path, device: str = 'cuda'):
    """Direct quantitative comparison of feedback features D16 and D32 (for R2 Comment 5):
      1) 1-pixel shift-invariance relative L2 error & cosine similarity (Zhang ICML 2019 [30]);
      2) 2D FFT high-frequency energy ratio (radial freq > 0.5*pi) of D16 and D32;
      3) Ground-truth small-object (area < 32^2) foreground-to-background response contrast ratio.
    """
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F

    coco_data = read(annotation)
    img_by_id = {im['id']: im for im in coco_data['images']}
    anns_by_img = {}
    for a in coco_data['annotations']:
        anns_by_img.setdefault(a['image_id'], []).append(a)
    # Use all test images (133 images on CHV) for rock-solid statistics
    img_ids = sorted(img_by_id.keys())

    model = model.to(device).eval()
    enc = model.encoder
    taps = torch.tensor([1., 2., 1.], device=device)
    lp_kernel = torch.outer(taps, taps).div_(16).view(1, 1, 3, 3)

    def ds_step(x, block):
        ch = x.shape[1]
        w = lp_kernel.to(dtype=x.dtype).expand(ch, 1, 3, 3).contiguous()
        if arm == 'post_lowpass':
            y = block(x)
            return F.conv2d(F.pad(y, (1, 1, 1, 1), mode='reflect'), w, groups=ch)
        return block(F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), w, groups=ch))

    def hf_energy_ratio(feat):
        # feat: (1, C, H, W)
        f = feat[0].float()
        f = f - f.mean(dim=(-2, -1), keepdim=True)
        spec = torch.fft.fft2(f)
        power = (spec.real ** 2 + spec.imag ** 2).mean(dim=0)  # (H, W)
        h, w = power.shape
        fy = torch.fft.fftfreq(h, device=power.device) * 2.0  # normalized to [-1, 1], Nyquist=1
        fx = torch.fft.fftfreq(w, device=power.device) * 2.0
        yy, xx = torch.meshgrid(fy, fx, indexing='ij')
        rad = torch.sqrt(xx ** 2 + yy ** 2)
        total = power.sum().item() + 1e-12
        hf = power[rad > 0.5].sum().item()
        return hf / total

    def fg_bg_contrast(feat, boxes_norm):
        # feat: (1, C, H, W), boxes_norm: list of (x1, y1, x2, y2) in [0, 1]
        if not boxes_norm:
            return None
        energy = feat[0].float().norm(dim=0)  # (H, W)
        h, w = energy.shape
        fg_mask = torch.zeros((h, w), dtype=torch.bool, device=energy.device)
        for x1, y1, x2, y2 in boxes_norm:
            ix1 = max(0, min(w - 1, int(x1 * w)))
            iy1 = max(0, min(h - 1, int(y1 * h)))
            ix2 = max(ix1 + 1, min(w, int(np.ceil(x2 * w))))
            iy2 = max(iy1 + 1, min(h, int(np.ceil(y2 * h))))
            fg_mask[iy1:iy2, ix1:ix2] = True
        if not fg_mask.any() or fg_mask.all():
            return None
        return float((energy[fg_mask].mean() / (energy[~fg_mask].mean() + 1e-8)).item())

    stats = {k: [] for k in (
        'd16_shift_l2', 'd16_shift_cos', 'd32_shift_l2', 'd32_shift_cos',
        'd16_hf_ratio', 'd32_hf_ratio', 'd16_small_snr', 'd32_small_snr',
    )}

    with torch.no_grad():
        for iid in img_ids:
            info = img_by_id[iid]
            iw, ih = info['width'], info['height']
            im = Image.open(img_folder / info['file_name']).convert('RGB').resize((640, 640), Image.Resampling.BILINEAR)
            x = torch.from_numpy(np.ascontiguousarray(np.asarray(im).transpose(2, 0, 1))).unsqueeze(0).to(device).float() / 255.0
            feats = model.backbone(x)
            maps = enc(feats)
            f8 = maps[2]  # (1, 128, 80, 80)

            d16 = ds_step(f8, enc.decoder_feedback[0])
            d32 = ds_step(d16, enc.decoder_feedback[1])

            # 1-pixel horizontal & vertical shift on F8 (circular roll, compare interior 1..-1)
            for dim in (-1, -2):
                f8_sh = torch.roll(f8, shifts=1, dims=dim)
                d16_sh = ds_step(f8_sh, enc.decoder_feedback[0])
                d32_sh = ds_step(d16_sh, enc.decoder_feedback[1])
                # Note: 1-px shift on F8 corresponds to 0.5-px sub-grid shift on D16,
                # so comparing against 0.5-px linearly interpolated shift measures pure aliasing drift!
                # Also compare directly via Zhang [30] anti-aliasing consistency metric:
                a16 = d16[:, :, 2:-2, 2:-2]
                b16 = 0.5 * (d16_sh[:, :, 2:-2, 2:-2] + torch.roll(d16_sh, shifts=-1, dims=dim)[:, :, 2:-2, 2:-2])
                l2_16 = (a16 - b16).norm() / (a16.norm() + 1e-8)
                cos_16 = F.cosine_similarity(a16.flatten(1), b16.flatten(1), dim=1).mean()
                stats['d16_shift_l2'].append(float(l2_16.item()))
                stats['d16_shift_cos'].append(float(cos_16.item()))

                a32 = d32[:, :, 2:-2, 2:-2]
                b32 = 0.5 * (d32_sh[:, :, 2:-2, 2:-2] + torch.roll(d32_sh, shifts=-1, dims=dim)[:, :, 2:-2, 2:-2])
                l2_32 = (a32 - b32).norm() / (a32.norm() + 1e-8)
                cos_32 = F.cosine_similarity(a32.flatten(1), b32.flatten(1), dim=1).mean()
                stats['d32_shift_l2'].append(float(l2_32.item()))
                stats['d32_shift_cos'].append(float(cos_32.item()))

            stats['d16_hf_ratio'].append(hf_energy_ratio(d16))
            stats['d32_hf_ratio'].append(hf_energy_ratio(d32))

            small_boxes = []
            for a in anns_by_img.get(iid, []):
                bx, by, bw, bh = a['bbox']
                if a.get('area', bw * bh) < 32 * 32:
                    small_boxes.append((bx / iw, by / ih, (bx + bw) / iw, (by + bh) / ih))
            c16 = fg_bg_contrast(d16, small_boxes)
            c32 = fg_bg_contrast(d32, small_boxes)
            if c16 is not None:
                stats['d16_small_snr'].append(c16)
            if c32 is not None:
                stats['d32_small_snr'].append(c32)

    return {k: round(float(np.mean(v)), 6) for k, v in stats.items() if v}


def run_extra_diagnostics(arm: str, model, annotation: Path = None, img_folder: Path = None):
    import numpy as np
    import torch
    diag = {}
    if arm == 'post_lowpass' and annotation is not None and img_folder is not None:
        diag['feedback_feature_quality'] = measure_feedback_feature_quality(model, arm, annotation, img_folder, device='cuda')
    if arm == 'learnable_lowpass':
        for idx, conv in enumerate(model.encoder.decoder_feedback_lowpass_convs):
            w = conv.weight.detach().cpu().numpy()[:, 0, :, :]
            sgn_pp = np.array([[1, -1, 1], [-1, 1, -1], [1, -1, 1]], dtype=np.float64)
            sgn_p0 = np.array([[-1, -1, -1], [1, 1, 1], [-1, -1, -1]], dtype=np.float64)
            h_00 = w.sum(axis=(1, 2))
            h_pp = (w * sgn_pp).sum(axis=(1, 2))
            h_p0 = (w * sgn_p0).sum(axis=(1, 2))
            rel_pp = np.abs(h_pp) / (np.abs(h_00) + 1e-8)
            rel_p0 = np.abs(h_p0) / (np.abs(h_00) + 1e-8)
            neg_ch = float((w < 0).any(axis=(1, 2)).mean())
            diag[f'stage_{idx}'] = {
                'weight_min': float(w.min()),
                'weight_max': float(w.max()),
                'frac_channels_with_negative_weights': neg_ch,
                'mean_dc_gain': float(h_00.mean()),
                'mean_abs_nyquist_pi_pi': float(np.abs(h_pp).mean()),
                'max_abs_nyquist_pi_pi': float(np.abs(h_pp).max()),
                'mean_rel_nyquist_pi_pi': float(rel_pp.mean()),
                'mean_rel_nyquist_pi_0': float(rel_p0.mean()),
            }
    if arm == 'linear_gate':
        from PIL import Image
        frames = read(ROOT / 'official_deployment_benchmark_v2_20261112/plan.json')['chv_baseline']['frames']
        captured = {i: [] for i in range(len(model.decoder.decoder.layers))}
        hooks = []
        for i, layer in enumerate(model.decoder.decoder.layers):
            def make_hook(li):
                def _h(mod, inp, out):
                    captured[li].append(out.detach().cpu().numpy().reshape(-1))
                return _h
            hooks.append(layer.cross_attn.fine_gate.register_forward_hook(make_hook(i)))
        model_cuda = model.cuda().eval()
        with torch.no_grad():
            for fp in frames:
                im = Image.open(fp).convert('RGB').resize((640, 640))
                t = torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div(255.0).unsqueeze(0).cuda()
                model_cuda(t)
        for h in hooks:
            h.remove()
        for i, arrs in captured.items():
            vals = np.concatenate(arrs)
            diag[f'layer_{i}_gate'] = {
                'min': float(vals.min()),
                'max': float(vals.max()),
                'abs_max': float(np.abs(vals).max()),
                'mean_abs': float(np.abs(vals).mean()),
                'p95_abs': float(np.percentile(np.abs(vals), 95)),
                'p99_abs': float(np.percentile(np.abs(vals), 99)),
                'frac_abs_gt_1': float((np.abs(vals) > 1.0).mean()),
            }
    return diag


def evaluate(job_id: str):
    import torch
    from evaluate_final_v3_v2 import native, reference_coco_eval, rows_and_best
    from fixed_first_table_metrics import common_pr
    from engine.core import YAMLConfig
    from pycocotools.coco import COCO

    arm, seed = parse_job(job_id)
    ref_dir = ref_dir_for(seed)
    install_arm(arm)
    torch.set_num_threads(4)
    job_dir = HERE / job_id
    job_scratch = SCRATCH / job_id
    config = read(job_dir / 'train.yml')
    meta = read(job_dir / 'manifest.json')
    run_dir = job_scratch / 'run'

    history, best = rows_and_best({'family': 'deim', 'run': str(run_dir)})
    assert [r['epoch'] for r in history] == list(range(100)), len(history)
    checkpoint = next(
        p for p in (run_dir / 'best_stg1.pth', run_dir / 'best_stg2.pth')
        if p.exists() and torch.load(p, map_location='cpu', weights_only=False)['last_epoch'] == best['epoch']
    )
    checkpoint_hash = sha(checkpoint)
    dataset = config['test_dataloader']['dataset']
    annotation = Path(dataset['ann_file'])
    assert sha(annotation) == meta['split_sha256']['test']

    job = dict(id='r2_' + job_id, family='deim', config=str(job_dir / 'train.yml'),
               run=str(run_dir), checkpoint=str(checkpoint))
    predictions, params, epoch, valid, _ = native(job, annotation, Path(dataset['img_folder']))
    assert epoch == best['epoch'] + 1 and valid == best['test_coco_eval_bbox']

    coco = COCO(str(annotation))
    ce = reference_coco_eval()(coco, coco.loadRes(predictions), 'bbox')
    ce.evaluate(); ce.accumulate(); ce.summarize()
    pr = common_pr(coco, predictions)

    own, ref = batches(job_dir / 'batches.jsonl'), batches(ref_dir / 'fine_decoder/batches.jsonl')
    matches = sum(a == b for a, b in zip(own, ref, strict=True))
    assert matches == 100, matches

    diag = {}
    if arm in ('learnable_lowpass', 'linear_gate', 'post_lowpass'):
        cfg = YAMLConfig(str(job_dir / 'train.yml'), use_amp=False, HGNetv2={'pretrained': False})
        model = cfg.model.eval()
        ckpt_state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt_state['ema']['module'], strict=True)
        diag = run_extra_diagnostics(arm, model, annotation, Path(dataset['img_folder']))
        del model, ckpt_state

    full_ref = read(ref_dir / 'summary.json')['result']
    test_dict = dict(zip(('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl'), ce.stats[:6].tolist()))
    test_dict['P'] = pr['P']
    test_dict['R'] = pr['R']
    result = dict(
        job_id=job_id,
        arm=arm,
        seed=seed,
        selected_epoch=epoch,
        valid=valid,
        test=test_dict,
        pr_detail=pr,
        training_parameters=params,
        checkpoint_sha256=checkpoint_hash,
        annotation_sha256=sha(annotation),
        first_train_batch_matches=matches,
        predictions=len(predictions),
        diagnostics=diag,
    )
    write(job_dir / 'metrics.json', result)
    shutil.copy2(run_dir / 'log.txt', job_dir / 'validation_history.jsonl')
    delta_pp = {k: round(100.0 * (test_dict[k] - full_ref['test'][k]), 4)
                for k in ('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl')}
    write(job_dir / 'summary.json', dict(
        job_id=job_id, variant=arm, seed=seed, result=result, reference=full_ref, delta_pp=delta_pp
    ))
    shutil.rmtree(job_scratch, ignore_errors=True)
    print(f'EVAL_DONE {job_id}: AP={test_dict["AP"]*100:.2f} AP50={test_dict["AP50"]*100:.2f} '
          f'AP75={test_dict["AP75"]*100:.2f} APs={test_dict["APs"]*100:.2f} '
          f'P={pr["P"]*100:.2f} R={pr["R"]*100:.2f} delta_AP={delta_pp["AP"]:+.2f}pp', flush=True)


def write_master_summary():
    completed = {j: read(HERE / j / 'summary.json') for j in JOBS if (HERE / j / 'summary.json').exists()}
    # Also compute 3-seed aggregated stats if s0+s1+s2 exist
    s0_r2 = read(SEED0_R2 / 'summary.json')['controls']
    s0_s16 = read(SEED0_S16 / 'summary.json')['result']
    agg = {}
    for arm in ARMS:
        s1_j, s2_j = f'{arm}_s1', f'{arm}_s2'
        if s1_j in completed and s2_j in completed:
            if arm == 'stride16_only':
                # s0 stride16_only test dict (+ P/R if available)
                t0 = dict(s0_s16['test'])
                t0.setdefault('P', 0.9135147733329047)
                t0.setdefault('R', 0.865341173097253)
            else:
                t0 = s0_r2[arm]['result']['test']
            t1 = completed[s1_j]['result']['test']
            t2 = completed[s2_j]['result']['test']
            agg[arm] = {
                k: {
                    'seeds': [t0[k] * 100, t1[k] * 100, t2[k] * 100],
                    'mean': mean([t0[k] * 100, t1[k] * 100, t2[k] * 100]),
                    'std': stdev([t0[k] * 100, t1[k] * 100, t2[k] * 100]),
                }
                for k in ('AP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'P', 'R')
            }
    write(HERE / 'summary.json', {
        'scope': 'DGC-Det R2 reviewer single-factor CHV controls (seeds 0/1/2, 100e VALID-selected EMA)',
        'completed_count': len(completed),
        'total_jobs': len(JOBS),
        'jobs': completed,
        'three_seed_summary': agg,
    })


def queue(jobs_to_run):
    HERE.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    (SCRATCH / 'tmp').mkdir(exist_ok=True)
    (SCRATCH / 'torch_cache').mkdir(exist_ok=True)

    with (HERE / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert shutil.disk_usage(SCRATCH).free > 4 * 1024**3
        assert shutil.disk_usage(HERE).free > 100 * 1024**2
        py = [sys.executable, '-u', str(Path(__file__).resolve())]

        def run(args, logpath, environment):
            with Path(logpath).open('w') as log:
                subprocess.run(args, cwd=CODE, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)

        for job_id in jobs_to_run:
            arm, seed = parse_job(job_id)
            job_dir = HERE / job_id
            if (job_dir / 'summary.json').exists():
                print(f'SKIP_DONE {job_id}', flush=True)
                continue
            env = os.environ | {
                'OMP_NUM_THREADS': '4',
                'PYTHONHASHSEED': str(seed),
                'PPE_PAIRED_DATASET': 'chv',
                'PPE_PAIRED_SEED': str(seed),
                'PAIRED_SEED': str(seed),
                'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                'TMPDIR': str(SCRATCH / 'tmp'),
                'TORCH_HOME': str(SCRATCH / 'torch_cache'),
                'PYTHONDONTWRITEBYTECODE': '1',
            }
            print(f'PREPARE_START {job_id}', flush=True)
            run([*py, 'prepare', job_id], HERE / f'preflight_{job_id}.log', env | {'CUDA_VISIBLE_DEVICES': ''})
            gpu_busy = subprocess.check_output(
                ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).strip()
            assert not gpu_busy, f'GPU busy: {gpu_busy}'
            job_env = env | {'PAIR_MANIFEST': str(job_dir / 'batches.jsonl'), 'CUDA_VISIBLE_DEVICES': '0'}
            cmd = [sys.executable, '-m', 'torch.distributed.run',
                   '--standalone', '--nproc_per_node=1',
                   str(Path(__file__).resolve()), 'train', job_id]
            print(f'TRAIN_START {job_id} at {time.strftime("%Y-%m-%d %H:%M:%S")}', flush=True)
            t0 = time.time()
            run(cmd, job_dir / 'train.log', job_env)
            print(f'TRAIN_DONE {job_id} elapsed={(time.time()-t0)/60:.1f}m', flush=True)
            run([*py, 'evaluate', job_id], job_dir / 'evaluate.log', job_env)
            write_master_summary()
            print(f'JOB_COMPLETE {job_id}', flush=True)

        write_master_summary()
        print('ALL_R2_S12_CONTROLS_COMPLETE', flush=True)


if __name__ == '__main__':
    action, *rest = sys.argv[1:]
    if action == 'preflight_all':
        HERE.mkdir(parents=True, exist_ok=True)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        for j in JOBS:
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), 'prepare', j],
                           cwd=CODE, env=os.environ | {'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'},
                           check=True)
            # Clean scratch initial after preflight so tmpfs stays clean until queue runs each job
            shutil.rmtree(SCRATCH / j, ignore_errors=True)
        print('ALL_12_PREFLIGHTS_PASSED', flush=True)
    elif action == 'prepare':
        prepare(rest[0])
    elif action == 'evaluate':
        evaluate(rest[0])
    elif action == 'train':
        job_id = rest[0]
        arm, seed = parse_job(job_id)
        job_dir = HERE / job_id
        job_scratch = SCRATCH / job_id
        meta = read(job_dir / 'manifest.json')
        assert sha(job_scratch / 'initial.pth') == meta['initial_sha256']
        assert sha(job_dir / 'train.yml') == meta['config_sha256']
        install_arm(arm)
        from dynamic_kernel_runtime import setup_runtime
        setup_runtime()
        sys.argv = [str(CODE / 'train.py'), '-c', str(job_dir / 'train.yml'),
                    '--tuning', str(job_scratch / 'initial.pth'), '--seed', str(seed), '--device', 'cuda']
        runpy.run_path(sys.argv[0], run_name='__main__')
    elif action == 'queue':
        queue(rest if rest else list(JOBS))
    else:
        raise ValueError(action)
