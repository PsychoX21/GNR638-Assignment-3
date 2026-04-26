import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import box_iou, encode_boxes
import math


class AnchorGenerator:
    def __init__(
        self,
        sizes=(32, 64, 128, 256, 512),
        aspect_ratios=(0.5, 1.0, 2.0),
        scales=(1.0, 2 ** (1 / 3), 2 ** (2 / 3)),
    ):
        self.sizes = sizes
        self.aspect_ratios = aspect_ratios
        self.scales = scales
        self._cache = {}

    def _base_anchors(self, size, device):
        anchors = []
        for scale in self.scales:
            for ratio in self.aspect_ratios:
                w = size * scale * math.sqrt(1.0 / ratio)
                h = size * scale * math.sqrt(ratio)
                anchors.append([-w / 2, -h / 2, w / 2, h / 2])
        return torch.tensor(anchors, dtype=torch.float32, device=device)

    def __call__(self, image_shape, feature_maps):
        strides = [8, 16, 32, 64, 128]
        cache_key = (image_shape, tuple(f.shape[-2:] for f in feature_maps))
        if cache_key in self._cache:
            return self._cache[cache_key]

        all_anchors = []
        for i, feat in enumerate(feature_maps):
            stride = strides[i]
            base = self._base_anchors(self.sizes[i], feat.device)
            _, _, fh, fw = feat.shape

            shifts_x = torch.arange(0, fw, dtype=torch.float32, device=feat.device) * stride + stride // 2
            shifts_y = torch.arange(0, fh, dtype=torch.float32, device=feat.device) * stride + stride // 2
            shifts_y, shifts_x = torch.meshgrid(shifts_y, shifts_x, indexing='ij')

            shifts = torch.stack(
                [shifts_x.flatten(), shifts_y.flatten(), shifts_x.flatten(), shifts_y.flatten()], dim=1
            )

            anchors = shifts.view(-1, 1, 4) + base.view(1, -1, 4)
            all_anchors.append(anchors.reshape(-1, 4))

        result = torch.cat(all_anchors, dim=0)
        self._cache[cache_key] = result
        return result


class RetinaNetLoss(nn.Module):
    def __init__(self, num_classes=20, alpha=0.25, gamma=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma

    def _focal_loss_per_image(self, cls_logits, target_classes):
        """Focal loss for one image. Normalized by that image's positive count."""
        valid = target_classes > -1
        logits = cls_logits[valid]
        targets = target_classes[valid]

        one_hot = torch.zeros(targets.shape[0], self.num_classes + 1, device=logits.device)
        one_hot.scatter_(1, targets.unsqueeze(1), 1.0)
        one_hot = one_hot[:, 1:]

        prob = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, one_hot, reduction='none')

        p_t = prob * one_hot + (1.0 - prob) * (1.0 - one_hot)
        alpha_t = self.alpha * one_hot + (1.0 - self.alpha) * (1.0 - one_hot)
        focal_weight = alpha_t * (1.0 - p_t).pow(self.gamma)

        num_pos = max(1, (targets > 0).sum().item())
        return (focal_weight * bce).sum() / num_pos

    def forward(self, anchors, cls_preds, reg_preds, targets):
        batch_size = cls_preds.shape[0]
        all_cls_targets = []
        all_reg_targets = []

        for i in range(batch_size):
            gt_boxes = targets[i]['boxes']
            gt_labels = targets[i]['labels']

            if gt_boxes.shape[0] == 0:
                cls_t = torch.zeros(anchors.shape[0], dtype=torch.long, device=anchors.device)
                reg_t = torch.zeros((anchors.shape[0], 4), device=anchors.device)
                all_cls_targets.append(cls_t)
                all_reg_targets.append(reg_t)
                continue

            ious = box_iou(anchors, gt_boxes)
            max_ious, max_idx = ious.max(dim=1)

            cls_t = gt_labels[max_idx]
            cls_t[max_ious < 0.4] = 0
            cls_t[(max_ious >= 0.4) & (max_ious < 0.5)] = -1

            for j in range(gt_boxes.shape[0]):
                best = ious[:, j].argmax()
                cls_t[best] = gt_labels[j]
                max_idx[best] = j

            reg_t = encode_boxes(gt_boxes[max_idx], anchors)

            all_cls_targets.append(cls_t)
            all_reg_targets.append(reg_t)

        all_cls_targets = torch.stack(all_cls_targets)
        all_reg_targets = torch.stack(all_reg_targets)

        # Normalize as per torchvision
        valid = all_cls_targets > -1
        logits = cls_preds[valid]
        valid_targets = all_cls_targets[valid]

        one_hot = torch.zeros(valid_targets.shape[0], self.num_classes + 1, device=logits.device)
        one_hot.scatter_(1, valid_targets.unsqueeze(1), 1.0)
        one_hot = one_hot[:, 1:]

        prob = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, one_hot, reduction='none')

        p_t = prob * one_hot + (1.0 - prob) * (1.0 - one_hot)
        alpha_t = self.alpha * one_hot + (1.0 - self.alpha) * (1.0 - one_hot)
        focal_weight = alpha_t * (1.0 - p_t).pow(self.gamma)

        global_num_pos = max(1, (all_cls_targets > 0).sum().item())
        cls_loss = (focal_weight * bce).sum() / global_num_pos

        pos = all_cls_targets > 0
        if pos.sum() > 0:
            reg_loss = F.smooth_l1_loss(
                reg_preds[pos], all_reg_targets[pos], beta=1.0, reduction='sum'
            ) / max(1, pos.sum().item())
        else:
            reg_loss = torch.tensor(0.0, device=cls_preds.device)

        return cls_loss, reg_loss
