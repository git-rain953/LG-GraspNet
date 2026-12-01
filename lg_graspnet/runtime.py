from pathlib import Path

import torch

from .model import LGGraspNet


ARCH = "lg-graspnet-clip-l14-336-dinov3-hplus16-v1"
ROOT = Path(__file__).resolve().parent.parent
INPUT_KEYS = ("clip_rgb", "dino_rgb", "tokens")


def build(checkpoints, device):
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = LGGraspNet(checkpoints, torch.bfloat16 if use_bf16 else torch.float32).to(device)
    return model, use_bf16


def load_for_inference(weights, checkpoints, device):
    """Load a frozen decoder, LoRA adapters and decoder, or a full export."""
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    if state["architecture"] != ARCH:
        raise ValueError("Incompatible grasp architecture")
    mode = state.get("mode", "frozen")
    config = state.get("config", {})
    if mode == "frozen":
        model, bf16 = build(checkpoints, device)
        model.decoder.load_state_dict(state["decoder"], strict=True)
    else:
        from .finetuning import FineTunedGraspNet
        model = FineTunedGraspNet(checkpoints, mode, rank=config.get("lora_rank") or 8,
                                  alpha=config.get("lora_alpha") or 16,
                                  lora_branch=config.get("lora_branch", "all"))
        if state.get("activation_checkpoint"):
            # Training groups the four upsampling layers into two sequential pairs.
            up = model.decoder.upsample
            model.decoder.upsample = torch.nn.Sequential(torch.nn.Sequential(up[0], up[1]),
                                                         torch.nn.Sequential(up[2], up[3]))
        if mode == "lora":
            trainable = {key for key, param in model.named_parameters() if param.requires_grad}
            if set(state["trainable_state"]) != trainable:
                raise ValueError("Export does not match the complete LoRA and decoder parameter set")
            model.load_state_dict(state["trainable_state"], strict=False)
        else:
            model.load_state_dict(state["model"], strict=True)
        bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        if not bf16:
            model.float()
        model.to(device)
    model.eval()
    return model, bf16, {"mode": mode, "step": state["step"], "config": config}


def forward_batch(model, batch, device, use_bf16):
    tensors = [batch[key].to(device) for key in INPUT_KEYS]
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        return model(*tensors)
