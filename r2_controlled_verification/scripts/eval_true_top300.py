"""Measure TRUE regressed initial Top-300 proposal boxes (init_ref_points_unact.sigmoid())
for 3-seed DGC-Det (coarse-only 16+32) vs 3-seed HDPM (all-scale 8+16+32) on CHV test set."""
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
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)


def box_iou_matrix(a, b):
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


def eval_true_top300(model, cfg_obj, stride8_in_pool: bool):
    ds = cfg_obj['test_dataloader']['dataset']
    ann_path = Path(ds['ann_file'])
    img_folder = Path(ds['img_folder'])
    coco_data = json.loads(ann_path.read_text())
    img_by_id = {im['id']: im for im in coco_data['images']}
    anns_by_img = {}
    for a in coco_data['annotations']:
        anns_by_img.setdefault(a['image_id'], []).append(a)

    model = model.eval()
    dec = model.decoder
    captured = {}

    orig_select = dec._select_topk
    orig_get_dec = dec._get_decoder_input

    def hooked_select(memory, outputs_logits, outputs_anchors_unact, topk):
        res = orig_select(memory, outputs_logits, outputs_anchors_unact, topk)
        _, topk_ind = torch.topk(outputs_logits.max(-1).values, topk, dim=-1)
        captured['topk_ind'] = topk_ind[0].detach().cpu().numpy()
        captured['total_anchors'] = int(outputs_logits.shape[1])
        return res

    def hooked_get_dec(*args, **kwargs):
        init_ref_contents, init_ref_points_unact, enc_topk_bboxes_list, enc_topk_logits_list = orig_get_dec(*args, **kwargs)
        captured['init_boxes'] = init_ref_points_unact[0].sigmoid().detach().cpu().numpy()  # (300, 4) cxcywh
        return init_ref_contents, init_ref_points_unact, enc_topk_bboxes_list, enc_topk_logits_list

    dec._select_topk = hooked_select
    dec._get_decoder_input = hooked_get_dec

    tot_gt = tot_small = 0
    rec50_all = rec75_all = rec50_small = rec75_small = 0
    best_ious_all, best_ious_small = [], []
    tot_props = bg_props = s8_props = s8_bg_props = coarse_props = coarse_bg_props = 0

    try:
        with torch.no_grad():
            for iid in sorted(img_by_id.keys()):
                info = img_by_id[iid]
                iw, ih = info['width'], info['height']
                im = Image.open(img_folder / info['file_name']).convert('RGB').resize((640, 640), Image.Resampling.BILINEAR)
                x = torch.from_numpy(np.ascontiguousarray(np.asarray(im).transpose(2, 0, 1))).unsqueeze(0).float() / 255.0
                captured.clear()
                model(x)
                props_xyxy = cxcywh_to_xyxy(captured['init_boxes'])
                inds = captured['topk_ind']
                n_total = captured['total_anchors']

                gt_boxes, gt_is_small = [], []
                for a in anns_by_img.get(iid, []):
                    bx, by, bw, bh = a['bbox']
                    gt_boxes.append([bx / iw, by / ih, (bx + bw) / iw, (by + bh) / ih])
                    gt_is_small.append(a.get('area', bw * bh) < 32 * 32)
                gt_arr = np.array(gt_boxes, dtype=np.float32) if gt_boxes else np.zeros((0, 4), dtype=np.float32)
                iou_mat = box_iou_matrix(props_xyxy, gt_arr)

                if len(gt_arr) > 0:
                    gt_best = iou_mat.max(axis=0)
                    for g_iou, is_sm in zip(gt_best, gt_is_small):
                        tot_gt += 1
                        best_ious_all.append(float(g_iou))
                        if g_iou >= 0.50: rec50_all += 1
                        if g_iou >= 0.75: rec75_all += 1
                        if is_sm:
                            tot_small += 1
                            best_ious_small.append(float(g_iou))
                            if g_iou >= 0.50: rec50_small += 1
                            if g_iou >= 0.75: rec75_small += 1

                prop_best = iou_mat.max(axis=1) if len(gt_arr) > 0 else np.zeros(len(props_xyxy))
                tot_props += len(prop_best)
                bg_props += int((prop_best < 0.50).sum())
                if stride8_in_pool:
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
        dec._get_decoder_input = orig_get_dec

    res = {
        'total_gt': tot_gt,
        'total_small_gt': tot_small,
        'recall_all_iou50': round(rec50_all / tot_gt * 100, 2),
        'recall_all_iou75': round(rec75_all / tot_gt * 100, 2),
        'recall_small_iou50': round(rec50_small / tot_small * 100, 2),
        'recall_small_iou75': round(rec75_small / tot_small * 100, 2),
        'mean_best_iou_all': round(float(np.mean(best_ious_all)), 4),
        'mean_best_iou_small': round(float(np.mean(best_ious_small)), 4),
        'bg_prop_frac_pct': round(bg_props / tot_props * 100, 2),
    }
    if stride8_in_pool:
        res['stride8_prop_share_pct'] = round(s8_props / tot_props * 100, 2)
        res['stride8_bg_frac_pct'] = round(s8_bg_props / max(1, s8_props) * 100, 2)
        res['coarse_bg_frac_pct'] = round(coarse_bg_props / max(1, coarse_props) * 100, 2)
    return res


if __name__ == '__main__':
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
        out = {}
        for s, d in dirs.items():
            cfg_obj = json.loads((d / 'train.yml').read_text())
            cfg = YAMLConfig(str(d / 'train.yml'), use_amp=False, HGNetv2={'pretrained': False})
            m = cfg.model.eval()
            st = torch.load(d / 'run/best_stg1.pth', map_location='cpu', weights_only=False)
            m.load_state_dict(st['ema']['module'], strict=True); del st
            out[f's{s}'] = eval_true_top300(m, cfg_obj, False)
            print(f'TRUE_TOP300 DGC_DET s{s}:', json.dumps(out[f's{s}']), flush=True)
        (out_dir / 'dgc_det_true_top300.json').write_text(json.dumps(out, indent=2))
    elif mode == 'hdpm':
        dirs = {
            0: ROOT / 'deimv2_coco_single_components_100e_20261111/chv_hdpm_only',
            1: ROOT / 'deimv2_coco_chv_multiseed_ablation_20261113/chv_s1/hdpm_only',
            2: ROOT / 'deimv2_coco_chv_multiseed_ablation_20261113/chv_s2/hdpm_only',
        }
        out = {}
        for s, d in dirs.items():
            cfg_obj = json.loads((d / 'train.yml').read_text())
            cfg = YAMLConfig(str(d / 'train.yml'), use_amp=False, HGNetv2={'pretrained': False})
            m = cfg.model.eval()
            st = torch.load(d / 'run/best_stg1.pth', map_location='cpu', weights_only=False)
            m.load_state_dict(st['ema']['module'], strict=True); del st
            out[f's{s}'] = eval_true_top300(m, cfg_obj, True)
            print(f'TRUE_TOP300 HDPM s{s}:', json.dumps(out[f's{s}']), flush=True)
        (out_dir / 'hdpm_true_top300.json').write_text(json.dumps(out, indent=2))
