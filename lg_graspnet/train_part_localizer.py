"""Adapt the grasp decoder with auxiliary part masks and a soft spatial score."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import SIDE, decode, frame, inputs, targets
from .evaluate_official import match
from .model import conv_block
from .objective import grasp_loss
from .official_checkpoint import write_json
from .runtime import INPUT_KEYS, ROOT, load_for_inference
from .train_official import GlobalBatches, lr_at


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


class PartData(Dataset):
    def __init__(self, manifest, mask_dir=None):
        self.manifest = manifest
        self.mask_dir = mask_dir
        with manifest.open() as stream:
            self.rows = [json.loads(line) for line in stream if line.strip()]
        if not self.rows or len({row["key"] for row in self.rows}) != len(self.rows):
            raise ValueError(f"Empty dataset or duplicate keys in {manifest}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.manifest.parent / row["image"]) as image:
            size = image.size
            sample = inputs(image, row["prompt"])
        sample["index"] = index
        sample["size"] = torch.tensor(size)
        if self.mask_dir is not None:
            sample["target"], sample["valid"] = targets(row["boxes"], *size)
            path = self.mask_dir / row.get("mask", row["key"] + ".png")
            with Image.open(path) as mask:
                pixels = np.array(mask)
            if pixels.shape != size[::-1] or not np.isin(pixels, [0, 1, 255]).all():
                raise ValueError(f"Invalid mask shape or binary values for {row['key']}")
            side, left, top = frame(*size)
            canvas = Image.new("L", (side, side), 0)
            canvas.paste(Image.fromarray((pixels > 0).astype(np.uint8)), (left, top))
            # Preserve small supervised parts; evaluation does not load any mask.
            sample["mask"] = torch.from_numpy(np.array(canvas.resize(
                (SIDE, SIDE), Image.Resampling.NEAREST)))[None]
        return sample


class PartDecoder(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder
        self.mask_head = nn.Sequential(conv_block(256, 48), nn.Conv2d(48, 1, 1))
        self.fusion_scale = nn.Parameter(torch.tensor(1.))
        nn.init.zeros_(self.mask_head[-1].weight)
        nn.init.zeros_(self.mask_head[-1].bias)
        self._mask_logits = None
        decoder.skips[-1].register_forward_hook(self._predict_mask)

    def _predict_mask(self, module, args, spatial):
        self._mask_logits = self.mask_head(spatial)

    def forward(self, features):
        maps = self.decoder(*features)
        mask = self._mask_logits
        self._mask_logits = None
        logits = F.interpolate(mask.float(), size=maps["quality_logits"].shape[-2:],
                               mode="bilinear", align_corners=False)
        maps["quality_logits"] = (maps["quality_logits"] +
                                  self.fusion_scale.clamp(0, 4) * (2 * logits.sigmoid() - 1))
        return maps, logits


def mask_loss(logits, target, valid):
    target = target.float()
    axes = (1, 2, 3)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * valid).sum(axes) / valid.sum(axes).clamp_min(1)
    prob = logits.sigmoid() * valid
    target = target * valid
    foreground = target.sum(axes)
    supported = (foreground > 0) & (foreground < valid.sum(axes))
    dice = 1 - (2 * (prob * target).sum(axes) + 1) / (prob.sum(axes) + foreground + 1)
    return ((bce + dice) * supported).sum() / supported.sum().clamp_min(1)


def forward(encoders, head, batch, device, bf16):
    tensors = [batch[k].to(device) for k in INPUT_KEYS]
    with torch.autocast(device.type, torch.bfloat16, enabled=bf16):
        with torch.no_grad():
            features = encoders(*tensors)
        return head(features)


def save_torch(path, payload):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def emit(path, value):
    with path.open("a") as stream:
        print(json.dumps(value, allow_nan=False), file=stream)
    print(json.dumps(value, allow_nan=False), flush=True)


def update_status(out, phase, **info):
    write_json(out / "status.json", {"phase": phase, "utc": now(), "pid": os.getpid(), **info})


def loader_kwargs(workers):
    return dict(num_workers=workers, **({"prefetch_factor": 1} if workers else {}))


@torch.inference_mode()
def evaluate(encoders, head, data, device, bf16, args, name, step):
    head.eval()
    update_status(args.out, "evaluating", split=name, step=step, target=args.steps, samples=len(data))
    destination = args.out / (name + ".predictions.jsonl")
    temporary = destination.with_suffix(".tmp")
    correct = area_correct = 0
    loader = DataLoader(data, batch_size=args.eval_batch, **loader_kwargs(args.workers))
    with temporary.open("w") as stream:
        for batch in loader:
            maps, _ = forward(encoders, head, batch, device, bf16)
            if not all(torch.isfinite(t).all().item() for t in maps.values()):
                raise FloatingPointError(f"Nonfinite evaluation output at {name}")
            for i, idx in enumerate(batch["index"].tolist()):
                row = data.rows[idx]
                prediction = decode(maps, i, *batch["size"][i].tolist())
                box = prediction["box_xywh_theta_deg"]
                result = match(box, row["boxes"])
                correct += result["success"]
                area_correct += result["area_success"]
                print(json.dumps(dict(key=row["key"], scene=row["scene"], box=box,
                                      confidence=prediction["confidence"], **result)), file=stream)
    temporary.replace(destination)
    stats = dict(step=step, samples=len(data), unique_images=len({r["scene"] for r in data.rows}),
                 manifest_sha256=digest(data.manifest), successes=correct, success_rate=correct/len(data),
                 area_successes=area_correct, area_success_rate=area_correct/len(data))
    write_json(args.out / (name + ".json"), stats)
    return stats


def config_for(args):
    return dict(variant="joint_part_mask_decoder_v1", weights=str(args.weights.resolve()),
                weights_sha256=digest(args.weights), train_sha256=digest(args.train), dev_sha256=digest(args.dev),
                test_seen_sha256=digest(args.test_seen), test_unseen_sha256=digest(args.test_unseen),
                mask_dir=str(args.mask_dir.resolve()), seed=args.seed, steps=args.steps, global_batch=args.batch,
                micro_batch=args.micro_batch, decoder_lr=args.decoder_lr, new_head_lr=args.head_lr,
                mask_weight=args.mask_weight, eval_every=args.eval_every, eval_batch=args.eval_batch,
                selection="highest dev top-1 success count, ties to earliest, step zero eligible",
                score="quality_logit + clamp(scale,0,4)*(2*sigmoid(upsampled_mask_logit)-1)",
                loss="focal + positive geometry + mask_weight*(valid BCE + Dice on nonempty nonfull masks); mean over microbatches")


def validate(args):
    if (min(args.steps, args.batch, args.micro_batch, args.eval_every, args.eval_batch, args.save_every) < 1
            or args.batch % args.micro_batch):
        raise ValueError("Batch must be divisible by micro-batch and all sizes must be positive")
    if args.workers < 0 or args.mask_weight <= 0 or min(args.head_lr, args.decoder_lr) <= 0:
        raise ValueError("Invalid workers, mask loss weight or learning rate")


def train(args):
    validate(args)
    args.out.mkdir(parents=True, exist_ok=True)
    config = config_for(args)
    cfg = args.out / "config.json"
    if cfg.is_file() and config != json.loads(cfg.read_text()):
        raise ValueError("Output directory already contains a different run")
    write_json(cfg, config)
    result_path = args.out / "results.json"
    if result_path.exists():
        print(result_path.read_text(), flush=True)
        return
    update_status(args.out, "loading", step=0, target=args.steps)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    base, bf16, source = load_for_inference(args.weights, ROOT / "checkpoints", device)
    if source["mode"] != "lora" or source["step"] != 30000 or source["config"].get("lora_branch", "all") != "all":
        raise ValueError("Expected the original three-branch step-30000 LoRA export")
    encoders = base.encoders.requires_grad_(False).eval()
    head = PartDecoder(base.decoder).to(device)
    head.decoder.requires_grad_(True)
    optim = torch.optim.AdamW([{"params": head.decoder.parameters()},
                               {"params": [*head.mask_head.parameters(), head.fusion_scale]}],
                              lr=args.head_lr, weight_decay=1e-4, fused=True)
    training = PartData(args.train, args.mask_dir)
    dev = PartData(args.dev)
    if {x["scene"] for x in training.rows} & {x["scene"] for x in dev.rows}:
        raise ValueError("Training and development scenes overlap")
    batches_per_epoch = len(training) // args.batch
    if not batches_per_epoch:
        raise ValueError("Training dataset is smaller than one global batch")
    weights_path, latest_path = args.out / "selected.pt", args.out / "latest.pt"
    trained_path = args.out / "best_trained.pt"
    if latest_path.is_file():
        ckpt = torch.load(latest_path, weights_only=True, map_location="cpu")
        head.load_state_dict(ckpt["head"])
        optim.load_state_dict(ckpt["optimizer"])
        step, best, best_trained = ckpt["step"], ckpt["best"], ckpt["best_trained"]
        del ckpt
    else:
        step, best_trained = 0, None
        best = evaluate(encoders, head, dev, device, bf16, args, "dev_step000000", 0)
        save_torch(weights_path, dict(step=0, head=head.state_dict()))
        emit(args.out / "development.jsonl", best)
        save_torch(latest_path, dict(step=0, head=head.state_dict(), optimizer=optim.state_dict(),
                                    best=best, best_trained=None))
    resume_step = step
    accumulation = args.batch // args.micro_batch
    head.train()
    epoch = -1
    while step < args.steps:
        micro_epoch, offset = divmod(step, batches_per_epoch)
        if micro_epoch != epoch:
            epoch = micro_epoch
            global_sampler = GlobalBatches(len(training), args.batch, args.seed, epoch, offset, 1, 0)
            sampler = (row[i:i+args.micro_batch] for row in global_sampler
                       for i in range(0, len(row), args.micro_batch))
            batches = iter(DataLoader(training, batch_sampler=sampler, **loader_kwargs(args.workers)))
        step += 1
        if step == resume_step + 1 or (step - 1) % args.eval_every == 0:
            update_status(args.out, "training", step=step-1, target=args.steps)
        started = monotonic()
        optim.zero_grad(set_to_none=True)
        for group, peak in zip(optim.param_groups, (args.decoder_lr, args.head_lr)):
            group["lr"] = lr_at(step, args.steps, peak)
        metrics = torch.zeros(5, device=device)
        for _ in range(accumulation):
            batch = next(batches)
            maps, logits = forward(encoders, head, batch, device, bf16)
            valid = batch["valid"].to(device)
            grasp = grasp_loss(maps, batch["target"].to(device), valid)
            auxiliary = mask_loss(logits, batch["mask"].to(device), valid)
            loss = grasp["total"] + args.mask_weight * auxiliary
            (loss / accumulation).backward()
            metrics += torch.stack([loss, grasp["quality"], grasp["angle"], grasp["size"], auxiliary]).detach()
            del maps, logits, grasp, auxiliary, loss
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        if step <= 3 or step % 25 == 0 or step == args.steps or step == resume_step+1:
            values = (metrics / accumulation).tolist()
            report = dict(step=step, epoch=epoch+1, target=args.steps, utc=now(), seconds=monotonic()-started,
                          losses=dict(zip(("total","quality","angle","size","mask"), values)),
                          grad_norm=float(norm), fusion_scale=float(head.fusion_scale.detach()))
            emit(args.out / "training.jsonl", report)
            update_status(args.out, "training", **report)
        scheduled_eval = step % args.eval_every == 0 or step == args.steps
        if scheduled_eval:
            stats = evaluate(encoders, head, dev, device, bf16, args, f"dev_step{step:06d}", step)
            emit(args.out / "development.jsonl", stats)
            if best_trained is None or stats["successes"] > best_trained["successes"]:
                best_trained = stats
                save_torch(trained_path, dict(step=step, head=head.state_dict()))
            if stats["successes"] > best["successes"]:
                best = stats
                save_torch(weights_path, dict(step=step, head=head.state_dict()))
            head.train()
        if scheduled_eval or step % args.save_every == 0:
            save_torch(latest_path, dict(step=step, head=head.state_dict(), optimizer=optim.state_dict(),
                                        best=best, best_trained=best_trained))
    selected = torch.load(weights_path, weights_only=True, map_location="cpu")
    if selected["step"] != best["step"]:
        raise ValueError("Selected checkpoint does not match development result")
    head.load_state_dict(selected["head"])
    del selected
    report = dict(variant=config["variant"], base_step=source["step"], completed_steps=args.steps,
                  selected_dev=best, best_trained_dev=best_trained, selection=config["selection"])
    for name, path in (("test_seen", args.test_seen), ("test_unseen", args.test_unseen)):
        data = PartData(path)
        if {r["scene"] for r in data.rows} & {r["scene"] for r in dev.rows}:
            raise ValueError(f"Development scenes overlap {name}")
        report[name] = evaluate(encoders, head, data, device, bf16, args, name, best["step"])
    s, u = report["test_seen"]["success_rate"], report["test_unseen"]["success_rate"]
    report["harmonic_mean"] = 2*s*u/(s+u) if s+u else 0.
    write_json(result_path, report)
    update_status(args.out, "complete", step=args.steps, selected_step=best["step"])
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "train", "dev", "test-seen", "test-unseen", "mask-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=12)
    parser.add_argument("--eval-every", type=int, default=600)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--decoder-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--mask-weight", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())
