"""Original image-diagonal MPDIoU for normalized boxes on square inputs.

Reference: Ma and Xu, arXiv:2307.07662, Algorithm 1. For square inputs,
pixel-coordinate corner distances divided by W**2+H**2 equal normalized
corner distances divided by 2. The three published configurations use square inputs.
"""
import torch
import torch.nn.functional as F

from engine.core import register
from engine.deim.deim_criterion import DEIMCriterion
from engine.deim.box_ops import box_cxcywh_to_xyxy, box_iou


def image_normalized_mpdiou_loss(src_boxes, target_boxes):
    """Eq. (12): unreduced per-pair MPDIoU on normalized square inputs."""
    src = box_cxcywh_to_xyxy(src_boxes.float())
    target = box_cxcywh_to_xyxy(target_boxes.float())
    iou = torch.diag(box_iou(src, target)[0])
    corner_distance_sq = (src - target).square().sum(dim=-1)
    return 1.0 - iou + corner_distance_sq / 2.0


@register()
class DEIMCriterionMPDIoUImageNorm(DEIMCriterion):
    """Replace only GIoU regression; preserve inherited matching and losses."""

    def loss_boxes(self, outputs, targets, indices, num_boxes, boxes_weight=None):
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat(
            [t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none').sum() / num_boxes
        loss_mpdiou = image_normalized_mpdiou_loss(src_boxes, target_boxes)
        if boxes_weight is not None:
            loss_mpdiou = loss_mpdiou * boxes_weight
        # Eq. (13): preserve the upstream weighted loss key and auxiliary dispatch.
        return {'loss_bbox': loss_bbox, 'loss_giou': loss_mpdiou.sum() / num_boxes}
