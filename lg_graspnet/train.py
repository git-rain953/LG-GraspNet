"""Train the language-conditioned decoder on a prepared Grasp-Anything++ manifest."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import GraspAnythingPP
from .objective import grasp_loss
from .runtime import ARCH, ROOT, build, forward_batch


def train(args):
    if min(args.steps, args.batch_size) < 1:
        raise ValueError("steps and batch size must be positive")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    data = GraspAnythingPP(args.manifest)
    if args.batch_size > len(data):
        raise ValueError("Batch size exceeds the number of samples in the manifest")
    args.out.mkdir(parents=True, exist_ok=False)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        generator=torch.Generator().manual_seed(args.seed), drop_last=True)
    model, bf16 = build(args.checkpoints, device)
    model.train()
    assert not model.encoders.training and not any(p.requires_grad for p in model.encoders.parameters())
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=args.lr, weight_decay=1e-4)
    iterator = iter(loader)
    report = {"architecture": ARCH, "seed": args.seed, "batch_size": args.batch_size, "lr": args.lr,
              "precision": "bf16 autocast" if bf16 else "fp32", "manifest": str(args.manifest.resolve()),
              "device": str(device), "trainable_params": sum(p.numel() for p in model.decoder.parameters()),
              "frozen_params": sum(p.numel() for p in model.encoders.parameters())}
    if device.type == "cuda":
        report["gpu"] = torch.cuda.get_device_name(device)
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        pred = forward_batch(model, batch, device, bf16)
        losses = grasp_loss(pred, batch["target"].to(device), batch["valid"].to(device))
        losses["total"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 1., error_if_nonfinite=True)
        if not grad_norm.item() or any(p.grad is not None for p in model.encoders.parameters()):
            raise RuntimeError("Unexpected gradient flow")
        before = model.decoder.quality.weight.detach().clone()
        optimizer.step()
        delta = float((model.decoder.quality.weight.detach() - before).abs().max())
        entry = {"step": step, "keys": list(batch["key"]), "loss": {k: v.item() for k, v in losses.items()},
                 "positive_pixels": batch["target"][:, 0].sum((1, 2)).int().tolist(),
                 "grad_norm_before_clip": grad_norm.item(), "quality_weight_max_change": delta}
        print(json.dumps(entry, allow_nan=False), flush=True)
        with (args.out / "metrics.jsonl").open("a") as f:
            print(json.dumps(entry, allow_nan=False), file=f)
    if device.type == "cuda":
        report["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device)/2**20, 1)
    report["last_batch"] = entry
    tmp = args.out / "decoder.pt.tmp"
    torch.save({"architecture": ARCH, "step": args.steps, "decoder": model.decoder.state_dict()}, tmp)
    tmp.replace(args.out / "decoder.pt")
    (args.out / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())
