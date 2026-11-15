"""YOLO's detection loss with one weight per ground-truth box.

The assigner hands each foreground anchor to one box, so a box's weight reaches the
loss through its anchors. Everything else is Ultralytics' own loss: same assigner, same
BCE, CIoU and DFL, same gains. Background anchors keep weight 1.

The normaliser is the WEIGHTED sum of the target scores. The weights therefore move
effort between objects without changing the loss's total scale, so lambda_t means the
same thing for every gamma, and gamma = 0 is exactly the stock loss (tested).
"""
import torch
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors

from size_weight import size_weight


class SizeWeightedLoss(v8DetectionLoss):
    def __init__(self, model, gamma, w_max=8.0):
        super().__init__(model)
        self.gamma, self.w_max = gamma, w_max

    def _per_anchor(self, gt_bboxes, target_gt_idx, fg_mask):
        """Weight of each anchor: its box's w(a) on the foreground, 1 elsewhere."""
        if not fg_mask.any():       # crops without objects: the assigner's index is a dummy
            return torch.ones_like(fg_mask, dtype=gt_bboxes.dtype)
        wh = (gt_bboxes[..., 2:] - gt_bboxes[..., :2]).clamp(min=0)
        weights = size_weight(wh.prod(-1), self.gamma, self.w_max)
        return torch.where(fg_mask, weights.gather(1, target_gt_idx), 1.0)

    def assign(self, preds, batch):
        """Ultralytics' target assignment, unchanged, with every tensor the loss needs."""
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
        anchors, strides = make_anchors(preds["feats"], self.stride, 0.5)
        size = len(pred_scores)
        imgsz = (torch.tensor(preds["feats"][0].shape[2:], device=self.device,
                              dtype=pred_scores.dtype) * self.stride[0])

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1),
                             batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), size, imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchors, pred_distri)
        _, target_bboxes, target_scores, fg_mask, gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * strides).type(gt_bboxes.dtype),
            anchors * strides, gt_labels, gt_bboxes, mask_gt)
        return (pred_distri, pred_scores, pred_bboxes, anchors, strides, imgsz, gt_bboxes,
                mask_gt, target_bboxes, target_scores, fg_mask, gt_idx)

    def forward_loss(self, preds, batch):
        """(box + cls + dfl) after the gains, with the size weights applied."""
        (pred_distri, pred_scores, pred_bboxes, anchors, strides, imgsz, gt_bboxes, _,
         target_bboxes, target_scores, fg_mask, gt_idx) = self.assign(preds, batch)
        w = self._per_anchor(gt_bboxes, gt_idx, fg_mask).unsqueeze(-1)
        weighted = target_scores * w            # the box loss reads its weight from here
        norm = weighted.sum().clamp(min=1)

        cls = (self.bce(pred_scores, target_scores.to(pred_scores.dtype)) * w).sum() / norm
        box, dfl = self.bbox_loss(pred_distri, pred_bboxes, anchors, target_bboxes / strides,
                                  weighted, norm, fg_mask, imgsz, strides)
        return box * self.hyp.box + cls * self.hyp.cls + dfl * self.hyp.dfl
