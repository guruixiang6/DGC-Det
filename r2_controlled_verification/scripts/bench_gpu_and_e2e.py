import json, statistics, sys, time
import os
from pathlib import Path
import numpy as np
from PIL import Image
import torch

ROOT = Path(os.environ.get('DGC_R2_ARCHIVE', 'runs/r2_archive')).expanduser().resolve()
os.environ['DGC_R2_ARCHIVE'] = str(ROOT)
R2 = ROOT / 'r2_reviewer_controls_chv_seed0_100e_20261208'
DEPLOY = ROOT / 'final_lowpass_chv_deployment_20261115'
MAIN = ROOT / 'final_lowpass_main_multiseed_100e_20261115'
sys.path.insert(0, str(DEPLOY))
from run_dfine_n_hm_v6_chvg import CODE, PATCH
sys.path[:0] = [str(CODE), str(PATCH), str(MAIN), str(R2)]

torch.set_num_threads(3)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
from engine.core import YAMLConfig

# Build s8 FIRST (before monkey-patching for s4)
from coarse_queries_fine_decoder import install as install_s8
install_s8()
cfg8 = YAMLConfig(str(ROOT / 'chv_decoder_antialias_feedback_seed0_100e_20261115/fine_decoder/train.yml'), use_amp=False)
cfg8.yaml_cfg['HGNetv2']['pretrained'] = False
m8 = cfg8.model.float().eval()
st = torch.load(ROOT / 'chv_decoder_antialias_feedback_seed0_100e_20261115/fine_decoder/run/best_stg1.pth', map_location='cpu', weights_only=False)
m8.load_state_dict(st['ema']['module'], strict=True)
del st
m8 = m8.deploy().cuda().eval()
post8 = cfg8.postprocessor.cuda().eval()

# Note: install_arm monkey-patches class methods on HybridEncoder/DFINETransformer,
# so we benchmark s8 & s4 in separate clean subprocesses OR check GPU-only forward per process!
import subprocess
if len(sys.argv) == 1:
    # Run clean GPU-only forward for s8 here, then spawn subprocess for s4
    x = torch.randn(1, 3, 640, 640, device='cuda')
    with torch.inference_mode():
        for _ in range(30):
            m8(x)
        t8 = []
        for _ in range(100):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            m8(x)
            torch.cuda.synchronize(); t8.append((time.perf_counter() - t0) * 1000)
    print(f'PURE_GPU_FWD s8: mean={statistics.mean(t8):.3f} med={statistics.median(t8):.3f} p95={np.percentile(t8,95):.3f}', flush=True)
    # Also run end-to-end on the exact 24 frames (Table 7 protocol) with 3 rounds
    plan = json.loads((DEPLOY / 'plan.json').read_text())
    frames = [Image.open(p).convert('RGB') for p in plan['chv_final']['frames']]
    def pred8(frame):
        arr = np.asarray(frame.resize((640, 640), Image.Resampling.BILINEAR))
        xx = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0).cuda().float() / 255
        sz = torch.tensor([[frame.width, frame.height]], device=xx.device)
        return {k: v.cpu() for k, v in post8(m8(xx), sz)[0].items()}
    with torch.inference_mode():
        for fr in frames[:8]: pred8(fr)
        e8 = []
        for _ in range(3):
            for fr in frames:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                pred8(fr)
                torch.cuda.synchronize(); e8.append((time.perf_counter() - t0) * 1000)
    print(f'E2E_T7 s8: mean={statistics.mean(e8):.3f} med={statistics.median(e8):.3f} p95={np.percentile(e8,95):.3f} fps={1000/statistics.mean(e8):.2f}', flush=True)
    subprocess.run([sys.executable, __file__, 's4'], check=True)
else:
    import run_r2_controls as r2
    r2.install_arm('stride4_c4')
    cfg4 = YAMLConfig(str(R2 / 'stride4_c4/train.yml'), use_amp=False)
    cfg4.yaml_cfg['HGNetv2']['pretrained'] = False
    m4 = cfg4.model.float().eval().deploy().cuda().eval()
    post4 = cfg4.postprocessor.cuda().eval()
    x = torch.randn(1, 3, 640, 640, device='cuda')
    with torch.inference_mode():
        for _ in range(30):
            m4(x)
        t4 = []
        for _ in range(100):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            m4(x)
            torch.cuda.synchronize(); t4.append((time.perf_counter() - t0) * 1000)
    print(f'PURE_GPU_FWD s4: mean={statistics.mean(t4):.3f} med={statistics.median(t4):.3f} p95={np.percentile(t4,95):.3f}', flush=True)
    plan = json.loads((DEPLOY / 'plan.json').read_text())
    frames = [Image.open(p).convert('RGB') for p in plan['chv_final']['frames']]
    def pred4(frame):
        arr = np.asarray(frame.resize((640, 640), Image.Resampling.BILINEAR))
        xx = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0).cuda().float() / 255
        sz = torch.tensor([[frame.width, frame.height]], device=xx.device)
        return {k: v.cpu() for k, v in post4(m4(xx), sz)[0].items()}
    with torch.inference_mode():
        for fr in frames[:8]: pred4(fr)
        e4 = []
        for _ in range(3):
            for fr in frames:
                torch.cuda.synchronize(); t0 = time.perf_counter()
                pred4(fr)
                torch.cuda.synchronize(); e4.append((time.perf_counter() - t0) * 1000)
    print(f'E2E_T7 s4: mean={statistics.mean(e4):.3f} med={statistics.median(e4):.3f} p95={np.percentile(e4,95):.3f} fps={1000/statistics.mean(e4):.2f}', flush=True)
