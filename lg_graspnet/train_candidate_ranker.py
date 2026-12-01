"""Fit a language-conditioned scorer on cached proposals from a frozen three-branch LoRA model."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import default_collate

from .data import SIDE, content_mask, corners, frame, inputs
from .evaluate_official import raster, raster_iou
from .runtime import INPUT_KEYS, ROOT, load_for_inference


K = 5
RADIUS = 32
CACHE_VERSION = 1


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def atomic_save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def read_rows(path):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or len({row["key"] for row in rows}) != len(rows):
        raise ValueError(f"Empty manifest or repeated keys: {path}")
    return rows


def candidate_peaks(maps, sizes, count=K, radius=RADIUS):
    """Successive maxima in original quality logits, suppressing a disk around each center."""
    raw = maps["quality_logits"][:, 0]
    valid = np.stack([content_mask(w, h) for w, h in sizes])
    remaining = raw.masked_fill(~torch.as_tensor(valid, device=raw.device), -torch.inf)
    axis = torch.arange(SIDE, device=raw.device)
    yy, xx = axis[None, :, None], axis[None, None, :]
    peaks = []
    for _ in range(count):
        values, indices = remaining.flatten(1).max(1)
        if not torch.isfinite(values).all():
            raise ValueError("Not enough distinct finite in-frame peaks")
        x, y = indices.remainder(SIDE), indices.div(SIDE, rounding_mode="floor")
        peaks.append(torch.stack((x, y), dim=-1))
        disk = (xx - x[:, None, None]).square() + (yy - y[:, None, None]).square() <= radius**2
        remaining = remaining.masked_fill(disk, -torch.inf)
    return torch.stack(peaks, dim=1)


def at_peaks(plane, centers):
    idx = (centers[..., 1] * SIDE + centers[..., 0])[:, None]
    return plane.flatten(2).gather(2, idx.expand(-1, plane.shape[1], -1)).transpose(1, 2)


def original_boxes(maps, centers, sizes):
    geo = torch.cat([at_peaks(maps[name], centers) for name in ("angle", "width", "height")], -1)
    params = torch.cat([centers, geo], -1).cpu().tolist()
    boxes = []
    for candidates, (width, height) in zip(params, sizes):
        side, left, top = frame(width, height)
        scale = side * math.sqrt(2)
        boxes.append([[float(np.clip((x + .5) * side / SIDE - left - .5, 0, width - 1)),
                       float(np.clip((y + .5) * side / SIDE - top - .5, 0, height - 1)),
                       w * scale, h * scale, math.degrees(.5 * math.atan2(s, c))]
                      for x, y, c, s, w, h in candidates])
    return boxes


def candidate_features(maps, dense, sentence, centers):
    """Language-conditioned point and oriented box descriptors, CLIP text and grasp geometry."""
    dirs = at_peaks(maps["angle"], centers)
    dims = torch.cat([at_peaks(maps[name], centers) for name in ("width", "height")], -1)
    theta = .5 * torch.atan2(dirs[..., 1], dirs[..., 0])
    half_w, half_h = (dims * (SIDE * math.sqrt(2) / 2)).unbind(-1)
    v, u = torch.meshgrid(torch.linspace(-.8, .8, 3, device=dense.device),
                          torch.linspace(-.9, .9, 5, device=dense.device), indexing="ij")
    dx, dy = half_w[..., None] * u.flatten(), half_h[..., None] * v.flatten()
    cs, sn = theta.cos()[..., None], theta.sin()[..., None]
    cx, cy = centers[..., :1], centers[..., 1:]
    grid = torch.stack((cx + dx * cs - dy * sn, cy + dx * sn + dy * cs), dim=-1)
    grid = (grid + .5) * (2 / SIDE) - 1
    pooled = F.grid_sample(dense.float(), grid, padding_mode="border", align_corners=False).mean(-1)
    logits = at_peaks(maps["quality_logits"], centers)
    text = F.normalize(sentence.float(), dim=-1)[:, None].expand(-1, centers.shape[1], -1)
    return torch.cat([at_peaks(dense, centers).float(), pooled.transpose(1, 2), text,
                      (centers + .5) / SIDE, dims, dirs, logits / 10, (logits - logits[:, :1]) / 10], -1)


def pixel_labels(candidates, targets):
    """Primary evaluator metric; rasterize GT once per instruction for all proposals."""
    truth = [(b[4], raster(b, corners(b))) for b in targets]
    labels = []
    for b in candidates:
        predicted = raster(b, corners(b))
        labels.append(any(abs((b[4] - angle + 90.) % 180. - 90.) <= 30.
                          and raster_iou(predicted, target) > .25 for angle, target in truth))
    return labels


def image_path(manifest, row, root):
    path = manifest.parent / row["image"]
    if not path.exists() and root is not None:
        return root / row["image"]
    return path


@torch.inference_mode()
def make_cache(model, bf16, source_digest, device, manifest, rows, split, args):
    folder = args.out / "cache" / split
    folder.mkdir(parents=True, exist_ok=True)
    identity = {"version": CACHE_VERSION, "weights_sha256": source_digest,
                "manifest_sha256": digest(manifest), "rows": len(rows), "extract_batch": args.extract_batch,
                "per_chunk": args.extract_batch * 16, "candidates": K, "radius": RADIUS}
    meta = folder / "metadata.json"
    if meta.exists() and json.loads(meta.read_text()) != identity:
        raise ValueError(f"Cache identity mismatch: {split}")
    atomic_json(meta, identity)
    paths = []
    dense_features = []
    def record_dense(_module, _inputs, output):
        dense_features.append(output)
    hook = model.decoder.upsample.register_forward_hook(record_dense)
    try:
        for start in range(0, len(rows), identity["per_chunk"]):
            end = min(start + identity["per_chunk"], len(rows))
            path = folder / f"{start:06d}_{end:06d}.pt"
            paths.append(path)
            if path.exists():
                continue
            features, labels, boxes = [], [], []
            for offset in range(start, end, args.extract_batch):
                batch = rows[offset:min(end, offset + args.extract_batch)]
                tensors, sizes = [], []
                for row in batch:
                    with Image.open(image_path(manifest, row, args.image_root)) as rgb:
                        sizes.append(rgb.size)
                        tensors.append(inputs(rgb, row["prompt"]))
                batch_inputs = default_collate(tensors)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    encoding = model.encoders(*(batch_inputs[key].to(device) for key in INPUT_KEYS))
                    maps = model.decoder(*encoding)
                centers = candidate_peaks(maps, sizes)
                proposals = original_boxes(maps, centers, sizes)
                local = candidate_features(maps, dense_features.pop(), encoding[4], centers).half().cpu()
                if not torch.isfinite(local).all():
                    raise FloatingPointError(f"Nonfinite features in {split} at {offset}")
                features.append(local)
                boxes.extend(proposals)
                labels.extend(pixel_labels(p, r["boxes"]) for p, r in zip(proposals, batch))
                if offset == 0:
                    progress = {"phase": "feature_cache", "split": split, "rows_done": len(batch),
                                "total_rows": len(rows), "first_batch": True,
                                "rank1_positive": sum(values[0] for values in labels)}
                    print(json.dumps(progress), flush=True)
                    atomic_json(args.out / "status.json", progress)
                del encoding, maps, batch_inputs
            atomic_save(path, {"features": torch.cat(features), "labels": torch.tensor(labels),
                               "boxes": torch.tensor(boxes, dtype=torch.float64)})
            state = {"phase": "feature_cache", "split": split, "rows_done": end, "total_rows": len(rows)}
            atomic_json(args.out / "status.json", state)
            print(json.dumps(state), flush=True)
    finally:
        hook.remove()
    return paths


def cache_tensors(paths):
    chunks = [torch.load(p, weights_only=True, map_location="cpu") for p in paths]
    return {name: torch.cat([c[name] for c in chunks]) for name in ("features", "labels", "boxes")}


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.region = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 96), nn.GELU())
        self.text = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 96), nn.GELU())
        self.score = nn.Sequential(nn.Linear(96 * 2 + 8, 96), nn.GELU(), nn.Linear(96, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, features):
        visual = self.region(features[..., :128])
        language = self.text(features[..., 128:896])
        geometry = features[..., 896:]
        correction = self.score(torch.cat((visual, visual * language, geometry), -1)).squeeze(-1)
        return features[..., -1] * 2.5 + correction


def loss_for(scores, labels):
    binary = F.binary_cross_entropy_with_logits(scores, labels.float())
    pairs = labels[:, :, None] & ~labels[:, None, :]
    margins = scores[:, :, None] - scores[:, None, :]
    pairwise = (F.softplus(-margins) * pairs).sum() / pairs.sum().clamp_min(1)
    return binary + pairwise


@torch.no_grad()
def assess(net, cached, device):
    net.eval()
    scores = torch.cat([net(f.float().to(device)).cpu() for f in cached["features"].split(128)])
    if not scores.isfinite().all():
        raise FloatingPointError("Nonfinite candidate scores")
    idx = scores.argmax(-1)
    labels = cached["labels"]
    orig = labels[:, 0]
    pred = labels[torch.arange(len(idx)), idx]
    summary = dict(samples=len(orig), successes=int(pred.sum()), success_rate=float(pred.sum()) / len(orig),
                   baseline_successes=int(orig.sum()), oracle_top5=int(labels.any(1).sum()),
                   gained=int((~orig & pred).sum()), lost=int((orig & ~pred).sum()))
    return summary, idx, scores


def fit(training, dev, args, device):
    torch.manual_seed(args.seed)
    model = Ranker().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001)
    last, best = args.out / "latest.pt", args.out / "best.pt"
    epoch, best_epoch = 0, 0
    trained_high, trained_epoch = -1, None
    if last.is_file():
        state = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        epoch, best_epoch, high = state["epoch"], state["best_epoch"], state["best_successes"]
        trained_high, trained_epoch = state["trained_best_successes"], state["trained_best_epoch"]
        atomic_save(best, {"model": state["best_model"], "epoch": best_epoch, "dev_successes": high})
    else:
        result, _, _ = assess(model, dev, device)
        high = result["successes"]
        atomic_save(best, {"model": model.state_dict(), "epoch": best_epoch, "dev_successes": high})
    n = len(training["labels"])
    for now in range(epoch + 1, args.epochs + 1):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed + now))
        total = 0.
        model.train()
        for indices in order.split(args.batch):
            f = training["features"][indices].to(device).float()
            y = training["labels"][indices].to(device)
            loss = loss_for(model(f), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(y)
        result, _, _ = assess(model, dev, device)
        if result["successes"] > trained_high:
            trained_high, trained_epoch = result["successes"], now
            atomic_save(args.out / "best_trained.pt", {"model": model.state_dict(), "epoch": now,
                        "dev_successes": trained_high})
        if result["successes"] > high:
            high, best_epoch = result["successes"], now
            atomic_save(best, {"model": model.state_dict(), "epoch": now, "dev_successes": high})
        selected = torch.load(best, map_location="cpu", weights_only=True)
        atomic_save(last, {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": now,
                           "best_epoch": best_epoch, "best_successes": high, "best_model": selected["model"],
                           "trained_best_epoch": trained_epoch, "trained_best_successes": trained_high})
        entry = {"phase": "training", "epoch": now, "target_epochs": args.epochs, "loss": total / n,
                 "dev": result, "best_epoch": best_epoch, "best_dev_successes": high,
                 "trained_best_epoch": trained_epoch, "trained_best_successes": trained_high}
        atomic_json(args.out / f"epoch_{now:03d}.json", entry)
        atomic_json(args.out / "status.json", entry)
        print(json.dumps(entry), flush=True)
    trained = torch.load(best, map_location=device, weights_only=True)
    model.load_state_dict(trained["model"])
    return model, trained["epoch"], {"epoch": trained_epoch, "dev_successes": trained_high}


def write_predictions(path, rows, data, idx, scores):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for i, (row, selected) in enumerate(zip(rows, idx.tolist())):
            record = {"key": row["key"], "scene": row["scene"], "rank": selected + 1,
                      "box": data["boxes"][i, selected].tolist(), "success": bool(data["labels"][i, selected]),
                      "baseline_success": bool(data["labels"][i, 0]), "candidate_scores": scores[i].tolist()}
            print(json.dumps(record, allow_nan=False), file=stream)
    tmp.replace(path)


def main(args):
    if min(args.epochs, args.batch, args.extract_batch) <= 0:
        raise ValueError("Batch sizes and epochs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    paths = {"train": args.train}
    if not args.cache_train_only:
        paths.update(dev=args.dev, test_seen=args.test_seen, test_unseen=args.test_unseen)
        if any(path is None for path in paths.values()):
            raise ValueError("Training and scoring require --dev, --test-seen and --test-unseen")
    rows = {s: read_rows(p) for s, p in paths.items()}
    if "dev" in rows:
        dev_scenes = {r["scene"] for r in rows["dev"]}
        for s in ("train", "test_seen", "test_unseen"):
            if any(r["scene"] in dev_scenes for r in rows[s]):
                raise ValueError(f"Development scene also appears in {s}")
    weights_hash = digest(args.weights)
    config = {"weights": str(args.weights.resolve()), "weights_sha256": weights_hash, "seed": args.seed,
              "train_batch": args.batch, "extract_batch": args.extract_batch, "epochs": args.epochs,
              "lr": args.lr, "selection": "maximum dev top-1 including epoch zero, earliest tie",
              "cache_version": CACHE_VERSION, "manifests": {s: digest(p) for s, p in paths.items()}}
    config_file = args.out / ("cache_train_config.json" if args.cache_train_only else "config.json")
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError("Run configuration differs")
    atomic_json(config_file, config)
    atomic_json(args.out / "status.json", {"phase": "loading_base", "weights_sha256": weights_hash})
    base, bf16, source = load_for_inference(args.weights, ROOT / "checkpoints", device)
    if source["mode"] != "lora" or source["step"] != 30000 or source["config"].get("lora_branch", "all") != "all":
        raise ValueError("Expected the 30K three-branch LoRA checkpoint")
    if source["config"].get("manifest_sha256") != config["manifests"]["train"]:
        raise ValueError("Ranker training manifest differs from base training manifest")
    base.requires_grad_(False)
    if args.cache_train_only:
        make_cache(base, bf16, weights_hash, device, paths["train"], rows["train"], "train", args)
        atomic_json(args.out / "status.json", {"phase": "train_cache_complete", "rows": len(rows["train"])})
        return
    def get(split):
        return cache_tensors(make_cache(base, bf16, weights_hash, device, paths[split], rows[split], split, args))
    train, dev = get("train"), get("dev")
    model, chosen, best_trained = fit(train, dev, args, device)
    del train
    summary = {"selected_epoch": chosen, "best_trained": best_trained, "protocol": "one top-1 box; integer-pixel IoU >0.25 and angle <=30",
               "source_sha256": weights_hash, "splits": {}}
    for split in ("dev", "test_seen", "test_unseen"):
        data = dev if split == "dev" else get(split)
        result, idx, scores = assess(model, data, device)
        write_predictions(args.out / f"{split}_predictions.jsonl", rows[split], data, idx, scores)
        result["manifest_sha256"] = config["manifests"][split]
        result["scenes"] = len({r["scene"] for r in rows[split]})
        summary["splits"][split] = result
    seen, unseen = (summary["splits"][s]["success_rate"] for s in ("test_seen", "test_unseen"))
    summary["harmonic_mean"] = 2 * seen * unseen / (seen + unseen) if seen + unseen else 0.
    atomic_json(args.out / "results.json", summary)
    atomic_json(args.out / "status.json", {"phase": "complete", **summary})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "train", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("dev", "test-seen", "test-unseen", "image-root"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--cache-train-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--extract-batch", type=int, default=12)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
