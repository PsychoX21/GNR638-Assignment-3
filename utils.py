import torch
import math


def box_area(boxes):
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def box_iou(boxes1, boxes2):
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]

    union = area1[:, None] + area2 - inter
    return inter / union


def encode_boxes(reference_boxes, proposals):
    wx, wy, ww, wh = 1.0, 1.0, 1.0, 1.0

    proposals_x1 = proposals[:, 0]
    proposals_y1 = proposals[:, 1]
    proposals_x2 = proposals[:, 2]
    proposals_y2 = proposals[:, 3]

    reference_boxes_x1 = reference_boxes[:, 0]
    reference_boxes_y1 = reference_boxes[:, 1]
    reference_boxes_x2 = reference_boxes[:, 2]
    reference_boxes_y2 = reference_boxes[:, 3]

    proposals_w = proposals_x2 - proposals_x1
    proposals_h = proposals_y2 - proposals_y1
    proposals_xc = proposals_x1 + 0.5 * proposals_w
    proposals_yc = proposals_y1 + 0.5 * proposals_h

    reference_boxes_w = reference_boxes_x2 - reference_boxes_x1
    reference_boxes_h = reference_boxes_y2 - reference_boxes_y1
    reference_boxes_xc = reference_boxes_x1 + 0.5 * reference_boxes_w
    reference_boxes_yc = reference_boxes_y1 + 0.5 * reference_boxes_h

    targets_dx = wx * (reference_boxes_xc - proposals_xc) / proposals_w.clamp(min=1e-6)
    targets_dy = wy * (reference_boxes_yc - proposals_yc) / proposals_h.clamp(min=1e-6)
    targets_dw = ww * torch.log(reference_boxes_w.clamp(min=1e-6) / proposals_w.clamp(min=1e-6))
    targets_dh = wh * torch.log(reference_boxes_h.clamp(min=1e-6) / proposals_h.clamp(min=1e-6))

    return torch.stack((targets_dx, targets_dy, targets_dw, targets_dh), dim=1)


def decode_boxes(rel_codes, boxes):
    wx, wy, ww, wh = 1.0, 1.0, 1.0, 1.0

    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    ctr_x = boxes[:, 0] + 0.5 * widths
    ctr_y = boxes[:, 1] + 0.5 * heights

    dx = rel_codes[:, 0] / wx
    dy = rel_codes[:, 1] / wy
    dw = rel_codes[:, 2] / ww
    dh = rel_codes[:, 3] / wh

    dw = torch.clamp(dw, max=math.log(1000.0 / 16))
    dh = torch.clamp(dh, max=math.log(1000.0 / 16))

    pred_ctr_x = dx * widths + ctr_x
    pred_ctr_y = dy * heights + ctr_y
    pred_w = torch.exp(dw) * widths
    pred_h = torch.exp(dh) * heights

    pred_boxes = torch.zeros_like(rel_codes)
    pred_boxes[:, 0] = pred_ctr_x - 0.5 * pred_w
    pred_boxes[:, 1] = pred_ctr_y - 0.5 * pred_h
    pred_boxes[:, 2] = pred_ctr_x + 0.5 * pred_w
    pred_boxes[:, 3] = pred_ctr_y + 0.5 * pred_h

    return pred_boxes
