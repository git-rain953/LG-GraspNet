"""Joint three-branch LoRA grasp prediction and online candidate ranking."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import SIDE
from .finetuning import FineTunedGraspNet
from .train_candidate_ranker import Ranker, at_peaks, candidate_peaks, original_boxes, pixel_labels


JOINT_ARCH = "lg-graspnet-joint-rank-v1"


def oriented_pool(dense, centers, directions, sizes):
    """Mean of the same 3x5 bilinear ROI samples used by the cached ranker."""
    angle = .5 * torch.atan2(directions[..., 1], directions[..., 0])
    half_width, half_height = (sizes * (SIDE * math.sqrt(2) / 2)).unbind(-1)
    vertical, horizontal = torch.meshgrid(
        torch.linspace(-.8, .8, 3, device=dense.device),
        torch.linspace(-.9, .9, 5, device=dense.device), indexing="ij")
    dx = half_width[..., None] * horizontal.flatten()
    dy = half_height[..., None] * vertical.flatten()
    cs, sn = angle.cos()[..., None], angle.sin()[..., None]
    x = (centers[..., :1] + dx * cs - dy * sn).clamp(0, SIDE - 1)
    y = (centers[..., 1:] + dx * sn + dy * cs).clamp(0, SIDE - 1)
    left, top = x.long(), y.long()
    right, bottom = (left + 1).clamp_max(SIDE - 1), (top + 1).clamp_max(SIDE - 1)
    fx, fy = x - left, y - top
    indices = torch.stack((top * SIDE + left, top * SIDE + right,
                           bottom * SIDE + left, bottom * SIDE + right), -1)
    weights = torch.stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), -1)
    # Gather in native dtype; only the actual ROI features are promoted to fp32.
    flat_indices = indices.flatten(1)[:, None].expand(-1, dense.shape[1], -1)
    neighbors = dense.flatten(2).gather(2, flat_indices).float()
    neighbors = neighbors.reshape(dense.shape[0], dense.shape[1], *indices.shape[1:])
    return (neighbors * weights[:, None]).sum(-1).mean(-1).transpose(1, 2)


def joint_features(maps, dense, sentence, centers):
    # Grasp supervision owns the quality and geometry heads. Treat candidate
    # coordinates, geometry and base scores as fixed observations of the scorer.
    directions = at_peaks(maps["angle"].detach(), centers)
    sizes = torch.cat([at_peaks(maps[key].detach(), centers) for key in ("width", "height")], -1)
    logits = at_peaks(maps["quality_logits"].detach(), centers)
    pooled = oriented_pool(dense, centers, directions, sizes)
    points = at_peaks(dense, centers).float()
    text = F.normalize(sentence.float(), dim=-1)[:, None].expand(-1, centers.shape[1], -1)
    return torch.cat((points, pooled, text, (centers + .5) / SIDE, sizes, directions,
                      logits / 10, (logits - logits[:, :1]) / 10), -1)


class JointGraspNet(FineTunedGraspNet):
    def __init__(self, checkpoints, rank=8, alpha=16):
        super().__init__(checkpoints, "lora", rank=rank, alpha=alpha, lora_branch="all")
        self.ranker = Ranker()

    def forward(self, clip_rgb, dino_rgb, tokens, sizes):
        encoded = self.encoders(clip_rgb, dino_rgb, tokens)
        # The quality conv receives the shared 384px features outside all
        # checkpointed blocks. Keep the decoder and its state-dict layout intact.
        shared = []
        handle = self.decoder.quality.register_forward_pre_hook(
            lambda _module, args: shared.append(args[0]))
        try:
            maps = self.decoder(*encoded)
        finally:
            handle.remove()
        with torch.no_grad():
            centers = candidate_peaks(maps, sizes)
        features = joint_features(maps, shared[0], encoded[4], centers)
        scores = self.ranker(features).float()
        return maps, centers, scores


@torch.no_grad()
def proposal_labels(maps, centers, sizes, gt_boxes):
    if len(sizes) != len(gt_boxes) or len(sizes) != centers.shape[0]:
        raise ValueError("A size and ground-truth box list are required for each image")
    proposals = original_boxes(maps, centers, sizes)
    labels = [pixel_labels(boxes, targets) for boxes, targets in zip(proposals, gt_boxes)]
    return torch.tensor(labels, dtype=torch.bool, device=centers.device)


def ranking_terms(scores, labels):
    """Return per-rank mean BCE and the numerator/count of the positive-negative pair loss."""
    binary = F.binary_cross_entropy_with_logits(scores.float(), labels.float())
    pairs = labels[:, :, None] & ~labels[:, None, :]
    margins = scores[:, :, None] - scores[:, None, :]
    return binary, (F.softplus(-margins) * pairs).sum(), pairs.sum()


def load_joint(weights, checkpoints, device):
    """Restore a joint export for inference with both proposal selection rules."""
    device = torch.device(device)
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    if state["architecture"] != JOINT_ARCH or state["mode"] != "lora_joint":
        raise ValueError("Expected a joint three-branch LoRA and candidate-ranker export")
    config = state["config"]
    model = JointGraspNet(checkpoints, rank=config.get("lora_rank", 8), alpha=config.get("lora_alpha", 16))
    if state.get("activation_checkpoint"):
        up = model.decoder.upsample
        model.decoder.upsample = nn.Sequential(nn.Sequential(up[0], up[1]), nn.Sequential(up[2], up[3]))
    params = {name for name, value in model.named_parameters() if value.requires_grad}
    if set(state["trainable_state"]) != params:
        raise ValueError("Joint export does not match the complete LoRA, decoder and ranker parameter set")
    model.load_state_dict(state["trainable_state"], strict=False)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if not bf16:
        model.float()
    model.to(device).eval()
    return model, bf16, {key: state[key] for key in ("architecture", "mode", "step", "config")}
