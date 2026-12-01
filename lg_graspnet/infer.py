"""Predict an oriented grasp from an image and prompt or from a batch manifest."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from torch.utils.data import default_collate

from .data import decode, inputs
from .runtime import ARCH, ROOT, forward_batch, load_for_inference


def select(args):
    if args.image is not None:
        if not args.prompt or args.keys:
            raise ValueError("Single-image inference takes --image and --prompt")
        return [(args.image, args.prompt, args.image.stem)]
    if args.prompt:
        raise ValueError("Manifest inference reads prompts from the manifest")
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if args.keys:
        by_key = {row["key"]: row for row in rows}
        rows = [by_key[key] for key in args.keys]
    else:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("Empty inference batch")
    return [(args.manifest.parent / r["image"], r["prompt"], r["key"]) for r in rows]


@torch.inference_mode()
def infer(args):
    selected = select(args)
    device = torch.device(args.device)
    model, bf16, state = load_for_inference(args.weights, args.checkpoints, device)
    images = []
    for path, _, _ in selected:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    batch = default_collate([inputs(im, prompt) for im, (_, prompt, _) in zip(images, selected)])
    maps = forward_batch(model, batch, device, bf16)
    if not all(torch.isfinite(value).all() for value in maps.values()):
        raise FloatingPointError("Invalid prediction map")
    args.out.mkdir(exist_ok=False, parents=True)
    results = []
    for i, (image, (path, prompt, key)) in enumerate(zip(images, selected)):
        pred = decode(maps, i, *image.size)
        result = dict(key=key, image=str(path.resolve()), prompt=prompt, image_size=image.size, **pred)
        results.append(result)
        draw = ImageDraw.Draw(image)
        polygon = [tuple(p) for p in pred["corners_xy"]]
        draw.line([*polygon, polygon[0]], fill=(255, 85, 30), width=3)
        x, y = pred["box_xywh_theta_deg"][:2]
        draw.ellipse((x-3, y-3, x+3, y+3), fill="yellow")
        image.save(args.out / f"prediction_{i:02d}.png")
    report = {"architecture": ARCH, "checkpoint_step": state["step"], "angle_convention": "degrees clockwise in image",
              "output_shapes": {k:list(v.shape) for k,v in maps.items()}, "predictions": results}
    (args.out / "predictions.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--manifest", type=Path)
    p.add_argument("--prompt")
    p.add_argument("--keys", nargs="+")
    p.add_argument("--limit", type=int, default=2)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--device", default="cuda")
    infer(p.parse_args())
