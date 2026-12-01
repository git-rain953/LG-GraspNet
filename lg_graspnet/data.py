"""Paired RGB/instruction preprocessing and grasp geometry in original image coordinates."""
import json
import math
from pathlib import Path

import clip
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


SIDE = 384
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
DINO_MEAN = (0.485, 0.456, 0.406)
DINO_STD = (0.229, 0.224, 0.225)


def frame(width, height):
    side = max(width, height)
    return side, (side - width) // 2, (side - height) // 2


def content_mask(width, height):
    side, left, top = frame(width, height)
    centers = (np.arange(SIDE) + 0.5) * side / SIDE
    x = (centers >= left) & (centers < left + width)
    y = (centers >= top) & (centers < top + height)
    return y[:, None] & x[None, :]


def inputs(image, prompt):
    image = image.convert("RGB")
    side, left, top = frame(*image.size)
    square = Image.new("RGB", (side, side), (0, 0, 0))
    square.paste(image, (left, top))
    def branch(size, interpolation, mean, std):
        return TF.normalize(TF.to_tensor(square.resize((size, size), interpolation)), mean, std)
    return {"clip_rgb": branch(336, Image.Resampling.BICUBIC, CLIP_MEAN, CLIP_STD),
            "dino_rgb": branch(SIDE, Image.Resampling.BILINEAR, DINO_MEAN, DINO_STD),
            "tokens": clip.tokenize(prompt, truncate=True)[0]}


def corners(box):
    """x right, y down, theta clockwise from +x to the width side in degrees."""
    x, y, w, h, degrees = box
    theta = math.radians(degrees)
    along = np.array([math.cos(theta), math.sin(theta)]) * w / 2
    across = np.array([-math.sin(theta), math.cos(theta)]) * h / 2
    c = np.array([x, y])
    return np.stack([c-along-across, c+along-across, c+along+across, c-along+across])


def targets(boxes, width, height):
    side, left, top = frame(width, height)
    scale = SIDE / side
    valid = content_mask(width, height)
    # One complete grasp owns each pixel. Resolve overlaps by closest center.
    distances = np.full((SIDE, SIDE), np.inf, dtype=np.float32)
    maps = np.zeros((5, SIDE, SIDE), dtype=np.float32)
    for ox, oy, w, h, degrees in boxes:
        if not (0 <= ox < width and 0 <= oy < height):
            continue
        x = (ox + left + 0.5) * scale - 0.5
        y = (oy + top + 0.5) * scale - 0.5
        theta = math.radians(degrees)
        cs, sn = math.cos(theta), math.sin(theta)
        # Keep the central third along the width axis and the full annotated height.
        a, b = w * scale / 6, h * scale / 2
        rx, ry = abs(cs) * a + abs(sn) * b, abs(sn) * a + abs(cs) * b
        x0, x1 = max(0, math.floor(x-rx)), min(SIDE, math.ceil(x+rx)+1)
        y0, y1 = max(0, math.floor(y-ry)), min(SIDE, math.ceil(y+ry)+1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dx, dy = xx-x, yy-y
        region = (np.abs(dx*cs + dy*sn) <= a) & (np.abs(-dx*sn + dy*cs) <= b)
        sl = np.s_[y0:y1, x0:x1]
        if not (region & valid[sl]).any():
            # Preserve subpixel compact centers when rasterization hits no sample.
            iy = int(np.clip(round(y), y0, y1-1)) - y0
            ix = int(np.clip(round(x), x0, x1-1)) - x0
            region[iy, ix] = True
        dist = dx*dx + dy*dy
        owned = region & valid[sl] & (dist < distances[sl])
        distances[sl][owned] = dist[owned]
        values = (1, math.cos(2*theta), math.sin(2*theta),
                  w / (side * math.sqrt(2)), h / (side * math.sqrt(2)))
        for plane, value in zip(maps, values):
            plane[sl][owned] = value
    if not maps[0].any():
        raise ValueError("Sample has no rasterizable positive center")
    return torch.from_numpy(maps), torch.from_numpy(valid[None])


def decode(output, index, width, height):
    side, left, top = frame(width, height)
    logits = output["quality_logits"][index, 0]
    valid = torch.as_tensor(content_mask(width, height), device=logits.device)
    y, x = divmod(int(logits.masked_fill(~valid, -torch.inf).argmax()), SIDE)
    c, s = output["angle"][index, :, y, x].tolist()
    length_scale = side * math.sqrt(2)
    box = [float(np.clip((x + .5) * side / SIDE - left - .5, 0, width-1)),
           float(np.clip((y + .5) * side / SIDE - top - .5, 0, height-1)),
           float(output["width"][index, 0, y, x]) * length_scale,
           float(output["height"][index, 0, y, x]) * length_scale,
           math.degrees(.5 * math.atan2(s, c))]
    return {"box_xywh_theta_deg": box, "corners_xy": corners(box).tolist(),
            "confidence": float(logits[y, x].sigmoid())}


class GraspAnythingPP(Dataset):
    def __init__(self, manifest):
        self.manifest = Path(manifest)
        with self.manifest.open() as stream:
            self.rows = [json.loads(line) for line in stream if line.strip()]
        if not self.rows:
            raise ValueError("Empty data manifest")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.manifest.parent / row["image"]) as image:
            sample = inputs(image, row["prompt"])
            sample["target"], sample["valid"] = targets(row["boxes"], *image.size)
        sample["key"] = row["key"]
        return sample
