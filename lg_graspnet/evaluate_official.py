"""Evaluate one final export on every instruction of an official test manifest."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Polygon
import torch
from torch.utils.data import default_collate

from .data import corners, decode, inputs
from .finetuning import LORA_BRANCHES
from .runtime import ROOT, forward_batch, load_for_inference


def raster(box, points):
    """Integer pixel centers inside a rectangle, using nonnegative image coordinates."""
    x0, y0 = np.maximum(0, np.ceil(points.min(axis=0)).astype(int))
    x1, y1 = np.maximum([x0, y0], np.floor(points.max(axis=0)).astype(int) + 1)
    y, x = np.ogrid[y0:y1, x0:x1]
    dx, dy = x-box[0], y-box[1]
    a = math.radians(box[4])
    c, s = math.cos(a), math.sin(a)
    inside = (abs(dx*c + dy*s) <= box[2]/2 + 1e-9) & (abs(dy*c - dx*s) <= box[3]/2 + 1e-9)
    return (x0, y0, x1, y1), inside, int(inside.sum())


def raster_iou(first, second):
    (ax, ay, ar, ab), am, na = first
    (bx, by, br, bb), bm, nb = second
    x, y, right, bottom = max(ax,bx), max(ay,by), min(ar,br), min(ab,bb)
    if x >= right or y >= bottom:
        return 0.
    overlap = int((am[y-ay:bottom-ay, x-ax:right-ax] & bm[y-by:bottom-by, x-bx:right-bx]).sum())
    return overlap / max(1, na + nb - overlap)


def match(box, ground_truth):
    pts = corners(box)
    poly, pixels = Polygon(pts), raster(box, pts)
    best_pixel, best_area = 0., 0.
    for target in ground_truth:
        angle_error = abs((box[4]-target[4]+90.) % 180. - 90.)
        if angle_error > 30.:
            continue
        target_pts = corners(target)
        other = Polygon(target_pts)
        overlap = poly.intersection(other).area
        if overlap > 0:
            iou = overlap / (poly.area + other.area - overlap)
            best_area = max(best_area, iou)
        best_pixel = max(best_pixel, raster_iou(pixels, raster(target, target_pts)))
    return {"pixel_iou": best_pixel, "area_iou": best_area,
            "success": best_pixel > .25, "area_success": best_area > .25}


@torch.inference_mode()
def evaluate(args):
    audit = json.loads((args.data/"split_audit.json").read_text())
    manifest = args.data / (args.split + ".jsonl")
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    expected = audit["splits"][args.split]
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    if sha != expected["manifest_sha256"] or len(rows) != expected["samples"]:
        raise ValueError("Official test manifest mismatch")
    if len({r["key"] for r in rows}) != len(rows) or not all(r["boxes"] for r in rows):
        raise ValueError("Invalid test keys or empty ground truth")
    device = torch.device("cuda:0")
    model, bf16, source = load_for_inference(args.weights, ROOT/"checkpoints", device)
    if (source["step"] != 30000 or source["mode"] != args.mode or
            source["config"]["manifest_sha256"] != audit["splits"]["train_seen"]["manifest_sha256"]):
        raise ValueError("Unexpected training checkpoint")
    branch = source["config"].get("lora_branch", "all") if source["mode"] == "lora" else None
    if args.lora_branch is not None and args.lora_branch != branch:
        raise ValueError("Unexpected LoRA branch in evaluation checkpoint")
    args.out.mkdir(exist_ok=False, parents=True)
    correct = area_correct = 0
    tmp = args.out/"predictions.jsonl.tmp"
    with tmp.open("x") as stream:
        for start in range(0, len(rows), args.batch):
            chunk = rows[start:start+args.batch]
            batch, sizes = [], []
            for row in chunk:
                with Image.open(args.data/row["image"]) as image:
                    sizes.append(image.size)
                    batch.append(inputs(image, row["prompt"]))
            maps = forward_batch(model, default_collate(batch), device, bf16)
            if not all(t.isfinite().all().item() for t in maps.values()):
                raise FloatingPointError(f"Nonfinite prediction in batch at offset {start}")
            for index, row in enumerate(chunk):
                pred = decode(maps, index, *sizes[index])
                box = pred["box_xywh_theta_deg"]
                result = match(box, row["boxes"])
                correct += result["success"]
                area_correct += result["area_success"]
                print(json.dumps({"key": row["key"], "scene": row["scene"], "prompt": row["prompt"],
                                  "box": box, "confidence": pred["confidence"], **result}, allow_nan=False),
                      file=stream)
            done = start + len(chunk)
            if start == 0 or done // 200 != start // 200 or done == len(rows):
                stream.flush()
                print(f"{args.mode} {args.split} {done}/{len(rows)}", flush=True)
    tmp.replace(args.out/"predictions.jsonl")
    summary = {"mode": source["mode"], "step": source["step"], "weights": str(args.weights.resolve()),
               "split": args.split, "manifest_sha256": sha, "samples": len(rows),
               "unique_images": len({r["scene"] for r in rows}), "successes": correct,
               "success_rate": correct/len(rows), "area_successes": area_correct,
               "area_success_rate": area_correct/len(rows), "batch": args.batch,
               "protocol": "top-1 quality argmax per instruction; original coordinates; angle <=30 (mod 180); IoU >0.25",
               "primary_iou": "integer pixel centers", "secondary_iou": "continuous polygon area"}
    if branch is not None:
        summary["lora_branch"] = branch
    temp = args.out/"summary.json.tmp"
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False))
    temp.replace(args.out/"summary.json")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("frozen","lora","full"), required=True)
    parser.add_argument("--lora-branch", choices=LORA_BRANCHES)
    parser.add_argument("--split", choices=("test_seen","test_unseen"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT/"datasets/grasp_pp_lgd_501904d")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    evaluate(parser.parse_args())
