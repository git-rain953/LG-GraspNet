"""Evaluate final joint LoRA weights with both candidate selectors and compare paired results."""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import default_collate

from .data import decode, inputs
from .evaluate_official import match
from .runtime import INPUT_KEYS, ROOT


SPLITS = ("test_seen", "test_unseen")
MODES = ("original_lora", "posttrained_ranker", "joint_off", "joint_on")
JOINT_ARCH = "lg-graspnet-joint-rank-v1"
ORIGINAL = ROOT / "runs/official_30k_20261126_031737/eval_top1_20261127_134339"
POSTTRAINED = ROOT / "runs/lora_opt_20261128"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, data):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        temp = Path(stream.name)
    temp.replace(path)


def manifest(data, split):
    path = data / (split + ".jsonl")
    audit = read_json(data / "split_audit.json")["splits"]
    expected = audit[split]
    rows = jsonl(path)
    if (sha(path) != expected["manifest_sha256"] or len(rows) != expected["samples"]
            or len({r["key"] for r in rows}) != len(rows) or any(not r["boxes"] for r in rows)):
        raise ValueError(f"Invalid official manifest: {split}")
    return rows, expected["manifest_sha256"], audit["train_seen"]["manifest_sha256"]


def tally(flags):
    n, hits = len(flags), sum(flags)
    return {"samples": n, "successes": hits, "success_rate": hits / n}


def difference(before, after):
    if len(before) != len(after):
        raise ValueError("Mismatched comparison denominators")
    gained = sum(b and not a for a, b in zip(before, after))
    lost = sum(a and not b for a, b in zip(before, after))
    return {"gained": gained, "lost": lost, "net": gained-lost,
            "delta_pp": 100 * (gained-lost) / len(before)}


def check_order(rows, predictions, name):
    expected = [(r["key"], r["scene"]) for r in rows]
    if expected != [(r["key"], r["scene"]) for r in predictions]:
        raise ValueError(f"Prediction key, scene or order differs: {name}")


def checked_flags(records):
    if any(type(r["success"]) is not bool for r in records):
        raise ValueError("Expected boolean success for every prediction")
    return [r["success"] for r in records]


def verify_counts(flags, stored):
    actual = tally(flags)
    if (stored["samples"] != actual["samples"] or stored["successes"] != actual["successes"]
            or not isclose(stored["success_rate"], actual["success_rate"])):
        raise ValueError("Prediction counts differ from recorded summary")


@torch.inference_mode()
def evaluate(args):
    from .joint_model import load_joint, original_boxes

    rows, manifest_sha, train_sha = manifest(args.data, args.split)
    out = args.out / args.split
    out.mkdir(exist_ok=True, parents=True)
    weight_sha = sha(args.weights)
    dest = out / "predictions.jsonl"
    receipt = out / "summary.json"
    if receipt.exists():
        previous = read_json(receipt)
        if (previous["weights_sha256"] != weight_sha or previous["manifest_sha256"] != manifest_sha
                or previous["batch"] != args.batch or previous["predictions_sha256"] != sha(dest)):
            raise ValueError(f"Existing evaluation differs: {out}")
        print(f"Verified completed {args.split}", flush=True)
        return
    device = torch.device("cuda:0")
    model, bf16, source = load_joint(args.weights, args.checkpoints, device)
    if (source["step"] != 30000 or source["architecture"] != JOINT_ARCH
            or source["mode"] != "lora_joint" or source["config"]["manifest_sha256"] != train_sha):
        raise ValueError("Joint checkpoint architecture, training manifest or step differs")
    flags = {"joint_off": [], "joint_on": []}
    changed = 0
    with NamedTemporaryFile(mode="w", dir=out, delete=False) as stream:
        temp = Path(stream.name)
        try:
            for start in range(0, len(rows), args.batch):
                chunk = rows[start:start+args.batch]
                samples, sizes = [], []
                for row in chunk:
                    with Image.open(args.data/row["image"]) as image:
                        sizes.append(image.size)
                        samples.append(inputs(image, row["prompt"]))
                batch = default_collate(samples)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    maps, centers, scores = model(*(batch[k].to(device) for k in INPUT_KEYS), sizes)
                if not all(torch.isfinite(t).all().item() for t in (*maps.values(), scores)):
                    raise FloatingPointError(f"Nonfinite values at offset {start}")
                boxes = original_boxes(maps, centers, sizes)
                selected = scores.argmax(-1).tolist()
                for i, (row, rank) in enumerate(zip(chunk, selected)):
                    off_box = decode(maps, i, *sizes[i])["box_xywh_theta_deg"]
                    if not np.allclose(off_box, boxes[i][0], rtol=0, atol=1e-6):
                        raise ValueError(f"First candidate differs from original decoder: {row['key']}")
                    off = dict(box=off_box, **match(off_box, row["boxes"]))
                    on = off if rank == 0 else dict(box=boxes[i][rank], **match(boxes[i][rank], row["boxes"]))
                    flags["joint_off"].append(off["success"])
                    flags["joint_on"].append(on["success"])
                    changed += int(rank != 0)
                    record = dict(key=row["key"], scene=row["scene"], chosen_candidate=rank+1,
                                  joint_off=off, joint_on=on)
                    print(json.dumps(record, allow_nan=False), file=stream)
                if start == 0 or (start+len(chunk)) // 200 != start // 200:
                    print(f"{args.split} {start+len(chunk)}/{len(rows)}", flush=True)
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    temp.replace(dest)
    result = dict(split=args.split, weights=str(args.weights.resolve()), weights_sha256=weight_sha,
                  step=30000, manifest_sha256=manifest_sha, train_sha256=train_sha,
                  source_architecture=JOINT_ARCH, batch=args.batch, samples=len(rows),
                  unique_scenes=len({r["scene"] for r in rows}), changed=changed,
                  protocol="one box/instruction; angle <=30 deg mod 180; integer-pixel IoU >0.25",
                  predictions_sha256=sha(dest), joint_off=tally(flags["joint_off"]),
                  joint_on=tally(flags["joint_on"]),
                  on_vs_off=difference(flags["joint_off"], flags["joint_on"]))
    write_json(receipt, result)
    print(json.dumps(result), flush=True)


def reference_flags(rows, split, manifest_sha, original, posttrained):
    comparison = read_json(posttrained / "comparison.json")
    sources = (("original_lora", "baseline", original / ("lora_"+split) / "predictions.jsonl"),
               ("posttrained_ranker", "ranker_selected", posttrained / "ranker" / (split+"_predictions.jsonl")))
    result = {}
    for name, ref, path in sources:
        info = comparison[ref]["splits"][split]
        if info["manifest_sha256"] != manifest_sha or info["predictions_sha256"] != sha(path):
            raise ValueError(f"Reference provenance differs: {name} {split}")
        predictions = jsonl(path)
        check_order(rows, predictions, name)
        flags = checked_flags(predictions)
        verify_counts(flags, info)
        result[name] = flags
    return result


def compare(args):
    weights_sha = sha(args.weights)
    result = {"weights_sha256": weights_sha, "step": 30000, "splits": {}, "harmonic_mean": {}}
    pairs = (("joint_off", "original_lora"), ("joint_off", "posttrained_ranker"),
             ("joint_on", "original_lora"), ("joint_on", "posttrained_ranker"),
             ("joint_on", "joint_off"))
    for split in SPLITS:
        rows, manifest_sha, train_sha = manifest(args.data, split)
        folder = args.out / split
        stats = read_json(folder / "summary.json")
        pred_path = folder / "predictions.jsonl"
        if (stats["step"] != 30000 or stats["weights_sha256"] != weights_sha
                or stats["manifest_sha256"] != manifest_sha or stats["train_sha256"] != train_sha
                or stats["predictions_sha256"] != sha(pred_path)):
            raise ValueError(f"Joint inference receipt differs: {split}")
        flags = reference_flags(rows, split, manifest_sha, args.original, args.posttrained)
        predictions = jsonl(pred_path)
        check_order(rows, predictions, split)
        for mode in ("joint_off", "joint_on"):
            flags[mode] = checked_flags([r[mode] for r in predictions])
            verify_counts(flags[mode], stats[mode])
        result["splits"][split] = {
            "samples": len(rows), "unique_scenes": stats["unique_scenes"], "manifest_sha256": manifest_sha,
            "models": {name:tally(values) for name, values in flags.items()},
            "paired": {f"{a}_vs_{b}":difference(flags[b], flags[a]) for a, b in pairs},
        }
    for mode in MODES:
        s,u = [result["splits"][sp]["models"][mode]["success_rate"] for sp in SPLITS]
        result["harmonic_mean"][mode] = 2*s*u/(s+u) if s+u else 0.
    result["harmonic_mean_delta_pp"] = {f"{a}_vs_{b}":100*(result["harmonic_mean"][a] -
                                                               result["harmonic_mean"][b]) for a,b in pairs}
    write_json(args.out / "comparison.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--split", choices=SPLITS)
    group.add_argument("--compare", action="store_true")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/grasp_pp_lgd_501904d")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--original", type=Path, default=ORIGINAL)
    parser.add_argument("--posttrained", type=Path, default=POSTTRAINED)
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Expected a positive --batch")
    (compare if args.compare else evaluate)(args)
