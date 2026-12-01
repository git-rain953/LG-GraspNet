"""Predict with a joint LoRA export on an RGB image and a text instruction."""
import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from torch.utils.data import default_collate

from .data import corners, inputs
from .infer import select
from .joint_model import load_joint, original_boxes
from .runtime import INPUT_KEYS, ROOT


@torch.inference_mode()
def infer(args):
    rows = select(args)
    device = torch.device(args.device)
    model, bf16, state = load_joint(args.weights, args.checkpoints, device)
    images = []
    for path, _, _ in rows:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    sizes = [image.size for image in images]
    batch = default_collate([inputs(image, row[1]) for image, row in zip(images, rows)])
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        maps, centers, scores = model(*(batch[key].to(device) for key in INPUT_KEYS), sizes)
    if not torch.isfinite(scores).all() or not all(t.isfinite().all() for t in maps.values()):
        raise FloatingPointError("Nonfinite joint prediction")
    boxes = original_boxes(maps, centers, sizes)
    args.out.mkdir(parents=True, exist_ok=True)
    predictions = []
    for i, (image, (path, prompt, key)) in enumerate(zip(images, rows)):
        scores_i = scores[i].float().tolist()
        best = max(range(len(scores_i)), key=scores_i.__getitem__)
        choices = {"off": 0, "on": best}
        output = {}
        for mode in (("off", "on") if args.ranking == "both" else (args.ranking,)):
            rank = choices[mode]
            box = boxes[i][rank]
            if not all(math.isfinite(x) for x in box):
                raise FloatingPointError(f"Nonfinite box for {key}")
            xy = [tuple(pt) for pt in corners(box).tolist()]
            output[mode] = {"candidate_rank": rank + 1, "box_xywh_theta_deg": box, "corners_xy": xy}
            preview = image.copy()
            ImageDraw.Draw(preview).line([*xy, xy[0]], fill=(255, 80, 35), width=3)
            preview.save(args.out / f"prediction_{i:02d}_{mode}.png")
        predictions.append({"key": key, "image": str(path.resolve()), "prompt": prompt,
                            "ranking_scores": scores_i, "predictions": output})
    result = {"checkpoint_step": state["step"], "weights": str(args.weights.resolve()), "results": predictions}
    temporary = args.out / "predictions.json.tmp"
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
    temporary.replace(args.out / "predictions.json")
    print(json.dumps({"step": state["step"], "instructions": len(predictions), "ranking": args.ranking}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--keys", nargs="+")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ranking", choices=("on", "off", "both"), default="on")
    infer(parser.parse_args())
