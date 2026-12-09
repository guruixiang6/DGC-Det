"""Comment (3) Option A + Comment (5) Reference: Zero-retrain 3-seed diagnostic on CHV test set.

Measures on all 133 CHV test images (3 seeds: s0, s1, s2):
  1) Comment (3): Initial encoder Top-300 candidate coverage / recall (All & Small area<32^2)
     and stride-8 background false-candidate ratio comparing:
       - DGC-Det (coarse-only stride 16+32 Top-300)
       - HDPM (all-scale stride 8+16+32 Top-300)
  2) Comment (5): Reference DGC-Det (pre-lowpass) D16 & D32 feedback feature quality
     (1-px shift L2/cos, 2D FFT high-freq energy ratio, small-object FG/BG SNR) across s0, s1, s2.
"""
import json
import sys
import os
from pathlib import Path
from statistics import mean, stdev
import numpy as np
from PIL import Image
import torch

ROOT = Path(os.environ.get('DGC_R2_ARCHIVE', 'runs/r2_archive')).expanduser().resolve()
os.environ['DGC_R2_ARCHIVE'] = str(ROOT)
R2_S12 = ROOT / 'r2_reviewer_controls_chv_s12_100e_20261209'
CODE = ROOT / 'code/DEIMv2'
PATCH = ROOT / 'sdaf_screen_patch'
SRC_DIR = ROOT / 'dgcf_no_lowpass_chv_s12_100e_20261117'
sys.path[:0] = [str(R2_S12), str(SRC_DIR), str(CODE), str(PATCH), str(ROOT / 'ultra_pkgs')]


def cxcywh_to_xyxy(boxes):
    # boxes: (N, 4) normalized [cx, cy, w, h]
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)


def box_iou_matrix(a, b):
    # a: (N, 4), b: (M, 4) xyxy
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-8)


def eval_top300_for_model(model, cfg_obj, stride8_in_pool: bool, device: str = 'cpu'):
    ds = cfg_obj['test_dataloader']['dataset']
    ann_path = Path(ds['ann_file'])
    img_folder = Path(ds['img_folder'])
    coco_data = json.loads(ann_path.read_text())
    img_by_id = {im['id']: im for im in coco_data['images']}
    anns_by_img = {}
    for a in coco_data['annotations']:
        anns_by_img.setdefault(a['image_id'], []).append(a)

    model = model.to(device).eval()
    dec = model.decoder

    # Capture initial encoder Top-300 ref points & indices via hook on _select_topk
    captured = {}
    orig_select = dec._select_topk

    def hooked_select(memory, outputs_logits, outputs_anchors_unact, topk):
        topk_memory, topk_logits, topk_anchors = orig_select(memory, outputs_logits, outputs_anchors_unact, topk)
        # Recompute topk_ind cleanly (matches DEIMTransformer._select_topk)
        _, topk_ind = torch.topk(outputs_logits.max(-1).values, topk, dim=-1)
        captured['topk_ind'] = topk_ind[0].detach().cpu().numpy()
        captured['topk_boxes'] = topk_anchors[0].sigmoid().detach().cpu().numpy()  # (300, 4) cxcywh
        captured['total_anchors'] = int(outputs_logits.shape[1])
        return topk_memory, topk_logits, topk_anchors

    dec._select_topk = hooked_select

    tot_gt = tot_small = 0
    rec50_all = rec30_all = rec50_small = rec30_small = 0
    best_ious_all, best_ious_small = [], []
    tot_props = 0
    bg_props = 0
    s8_props = 0
    s8_bg_props = 0
    coarse_props = 0
    coarse_bg_props = 0

    try:
        with torch.no_grad():
            for iid in sorted(img_by_id.keys()):
                info = img_by_id[iid]
                iw, ih = info['width'], info['height']
                im = Image.open(img_folder / info['file_name']).convert('RGB').resize((640, 640), Image.Resampling.BILINEAR)
                x = torch.from_numpy(np.ascontiguousarray(np.asarray(im).transpose(2, 0, 1))).unsqueeze(0).to(device).float() / 255.0
                captured.clear()
                model(x)
                props_xyxy = cxcywh_to_xyxy(captured['topk_boxes'])  # normalized [0,1]
                inds = captured['topk_ind']
                n_total = captured['total_anchors']

                gt_boxes = []
                gt_is_small = []
                for a in anns_by_img.get(iid, []):
                    bx, by, bw, bh = a['bbox']
                    gt_boxes.append([bx / iw, by / ih, (bx + bw) / iw, (by + bh) / ih])
                    gt_is_small.append(a.get('area', bw * bh) < 32 * 32)
                gt_arr = np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.zeros((0, 4), dtype=np.float32)
                iou_mat = box_iou_matrix(props_xyxy, gt_arr)  # (300, M)

                # Per-GT recall
                if len(gt_arr) > 0:
                    gt_best = iou_mat.max(axis=0)
                    for g_iou, is_sm in zip(gt_best, gt_is_small):
                        tot_gt += 1
                        best_ious_all.append(float(g_iou))
                        if g_iou >= 0.50:
                            rec50_all += 1
                        if g_iou >= 0.30:
                            rec30_all += 1
                        if is_sm:
                            tot_small += 1
                            best_ious_small.append(float(g_iou))
                            if g_iou >= 0.50:
                                rec50_small += 1
                            if g_iou >= 0.30:
                                rec30_small += 1

                # Per-proposal background fraction (IoU < 0.50 with all GT)
                prop_best = iou_mat.max(axis=1) if len(gt_arr) > 0 else np.zeros(len(props_xyxy))
                tot_props += len(prop_best)
                bg_props += int((prop_best < 0.50).sum())
                if stride8_in_pool:
                    # HDPM spatial_shapes = [[80,80], [40,40], [20,20]] -> stride-8 indices are [0, 6400)
                    assert n_total == 8400, n_total
                    is_s8 = inds < 6400
                    s8_props += int(is_s8.sum())
                    s8_bg_props += int((prop_best[is_s8] < 0.50).sum())
                    coarse_props += int((~is_s8).sum())
                    coarse_bg_props += int((prop_best[~is_s8] < 0.50).sum())
                else:
                    assert n_total == 2000, n_total
                    coarse_props += len(prop_best)
                    coarse_bg_props += int((prop_best < 0.50).sum())
    finally:
        dec._select_topk = orig_select

    res = {
        'total_gt': tot_gt,
        'total_small_gt': tot_small,
        'recall_all_iou50': round(rec50_all / tot_gt * 100, 3),
        'recall_all_iou30': round(rec30_all / tot_gt * 100, 3),
        'recall_small_iou50': round(rec50_small / tot_small * 100, 3),
        'recall_small_iou30': round(rec30_small / tot_small * 100, 3),
        'mean_best_iou_all': round(float(np.mean(best_ious_all)), 4),
        'mean_best_iou_small': round(float(np.mean(best_ious_small)), 4),
        'bg_prop_frac_iou50': round(bg_props / tot_props * 100, 3),
    }
    if stride8_in_pool:
        res['stride8_prop_share_pct'] = round(s8_props / tot_props * 100, 3)
        res['stride8_bg_frac_pct'] = round(s8_bg_props / max(1, s8_props) * 100, 3)
        res['coarse_bg_frac_pct'] = round(coarse_bg_props / max(1, coarse_props) * 100, 3)
    return res


def run_all():
    import run_r2_controls_s12 as r2s
    from engine.core import YAMLConfig

    mode = sys.argv[1]
    out_dir = R2_S12 / 'zero_retrain_diagnostics'
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == 'dgc_det':
        from coarse_queries_fine_decoder import install
        install()
        dirs = {
            0: ROOT / 'chv_decoder_antialias_feedback_seed0_100e_20261115/fine_decoder',
            1: ROOT / 'final_lowpass_main_multiseed_100e_20261115/chv_s1/fine_decoder',
            2: ROOT / 'final_lowpass_main_multiseed_100e_20261115/chv_s2/fine_decoder',
        }
        top300_res, fb_res = {}, {}
        for s, d in dirs.items():
            cfg_obj = json.loads((d / 'train.yml').read_text())
            cfg = YAMLConfig(str(d / 'train.yml'), use_amp=False, HGNetv2={'pretrained': False})
            model = cfg.model.eval()
            st = torch.load(d / 'run/best_stg1.pth', map_location='cpu', weights_only=False)
            model.load_state_dict(st['ema']['module'], strict=True)
            del st
            top300_res[f's{s}'] = eval_top300_for_model(model, cfg_obj, stride8_in_pool=False, device='cpu')
            ds = cfg_obj['test_dataloader']['dataset']
            fb_res[f's{s}'] = r2s.measure_feedback_feature_quality(model, 'full', Path(ds['ann_file']), Path(ds['img_folder']), device='cpu')
            print(f'DGC_DET s{s} top300:', json.dumps(top300_res[f's{s}']), flush=True)
            print(f'DGC_DET s{s} fb_qual:', json.dumps(fb_res[f's{s}']), flush=True)
        (out_dir / 'dgc_det_3seed_diag.json').write_text(json.dumps({'top300': top300_res, 'feedback_quality': fb_res}, indent=2))

    elif mode == 'hdpm':
        dirs = {
            0: ROOT / 'deimv2_coco_single_components_100e_20261111/chv_hdpm_only',
            1: ROOT / 'deimv2_coco_chv_multiseed_ablation_20261113/chv_s1/hdpm_only',
            2: ROOT / 'deimv2_coco_chv_multiseed_ablation_20261113/chv_s2/hdpm_only',
        }
        top300_res = {}
        for s, d in dirs.items():
            cfg_obj = json.loads((d / 'train.yml').read_text())
            cfg = YAMLConfig(str(d / 'train.yml'), use_amp=False, HGNetv2={'pretrained': False})
            model = cfg.model.eval()
            st = torch.load(d / 'run/best_stg1.pth', map_location='cpu', weights_only=False)
            model.load_state_dict(st['ema']['module'], strict=True)
            del st
            top300_res[f's{s}'] = eval_top300_for_model(model, cfg_obj, stride8_in_pool=True, device='cpu')
            print(f'HDPM s{s} top300:', json.dumps(top300_res[f's{s}']), flush=True)
        (out_dir / 'hdpm_3seed_diag.json').write_text(json.dumps({'top300': top300_res}, indent=2))


if __name__ == '__main__':
    run_all()
