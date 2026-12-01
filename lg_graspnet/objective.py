import torch
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss


def grasp_loss(pred, target, valid):
    quality = target[:, :1]
    positive = (quality > 0) & valid
    count = positive.sum().clamp_min(1)
    focal = sigmoid_focal_loss(pred["quality_logits"], quality, alpha=.25, gamma=2, reduction="none")
    loss_q = (focal * valid).sum() / count
    geometry = torch.cat([pred["angle"], pred["width"], pred["height"]], dim=1)
    error = F.smooth_l1_loss(geometry, target[:, 1:], reduction="none")
    angle = (error[:, :2] * positive).sum() / (2 * count)
    size = (error[:, 2:] * positive).sum() / (2 * count)
    return {"total": loss_q + angle + size, "quality": loss_q, "angle": angle, "size": size}
