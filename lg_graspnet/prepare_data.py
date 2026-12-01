"""Build a scene-bounded training manifest from the published Grasp-Anything++ archives."""
import argparse
from bisect import bisect_right
from contextlib import ExitStack
import io
import json
from pathlib import Path
import pickle
import tempfile
from zipfile import ZipFile

from PIL import Image
import torch


class JoinedReader:
    """Seek over the two byte ranges of the official image ZIP without copying them."""

    def __init__(self, files):
        self.files = files
        self.ends = []
        total = 0
        for file in files:
            total += file.seek(0, 2)
            self.ends.append(total)
        self.pos = 0

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        base = (0, self.pos, self.ends[-1])[whence]
        if base + offset < 0:
            raise OSError("Negative seek")
        self.pos = base + offset
        return self.pos

    def read(self, size=-1):
        end = self.ends[-1] if size < 0 else min(self.pos + size, self.ends[-1])
        chunks = []
        while self.pos < end:
            i = bisect_right(self.ends, self.pos)
            start = self.ends[i - 1] if i else 0
            file = self.files[i]
            file.seek(self.pos - start)
            chunk = file.read(min(end, self.ends[i]) - self.pos)
            if not chunk:
                raise EOFError("Incomplete image ZIP shard")
            chunks.append(chunk)
            self.pos += len(chunk)
        return b"".join(chunks)


class TextUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Expected a plain instruction string")


def read_images(raw, dest, count, offset):
    images = {}
    with ExitStack() as stack:
        files = [stack.enter_context((raw / name).open("rb")) for name in ("image_part_aa", "image_part_ab")]
        archive = stack.enter_context(ZipFile(JoinedReader(files)))
        skipped = 0
        for entry in archive.infolist():
            if not entry.filename.startswith("image/") or not entry.filename.endswith(".jpg"):
                continue
            if skipped < offset:
                skipped += 1
                continue
            scene = Path(entry.filename).stem
            if scene in images:
                raise ValueError(f"Duplicate image for {scene}")
            image = archive.read(entry)
            with Image.open(io.BytesIO(image)) as opened:
                opened.verify()
            (dest / "images" / (scene + ".jpg")).write_bytes(image)
            images[scene] = "images/" + scene + ".jpg"
            if len(images) == count:
                break
    return images


def read_selected(raw, archive_name, scenes, suffix, decode):
    records = {}
    prefix = archive_name + "/"
    with ZipFile(raw / (archive_name + ".zip")) as archive:
        for entry in archive.infolist():
            name = entry.filename
            if not name.startswith(prefix) or not name.endswith(suffix):
                continue
            key = name[len(prefix):-len(suffix)]
            scene = key.partition("_")[0]
            if scene in scenes:
                if key in records:
                    raise ValueError(f"Duplicate sample key {key}")
                records[key] = decode(archive.read(entry))
    return records


def instruction(data):
    sentence = TextUnpickler(io.BytesIO(data)).load()
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError("Expected a non-empty instruction")
    return sentence.strip()


def rectangles(data):
    tensor = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    if tensor.numel() == 0:
        return []
    if tensor.ndim != 2 or tensor.shape[1] != 6:
        raise ValueError(f"Unexpected grasp tensor shape {tensor.shape}")
    # The archive stores score, x, y, w, h, clockwise image-plane degrees.
    boxes = tensor[:, 1:]
    valid = torch.isfinite(boxes).all(1) & (boxes[:, 2:4] > 0).all(1)
    return boxes[valid].tolist()


def prepare(raw, out, count, offset):
    if count < 1 or offset < 0:
        raise ValueError("scenes must be positive and offset non-negative")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "prepared"
        (stage / "images").mkdir(parents=True)
        images = read_images(raw, stage, count, offset)
        print(f"Read {len(images)} scene images", flush=True)
        prompts = read_selected(raw, "grasp_instructions", images, ".pkl", instruction)
        print(f"Matched {len(prompts)} instructions", flush=True)
        boxes = read_selected(raw, "grasp_label_positive", images, ".pt", rectangles)
        selected = sorted(k for k in prompts.keys() & boxes.keys() if boxes[k])
        if not selected:
            raise ValueError("No matched image/instruction/positive-grasp triples")
        with (stage / "samples.jsonl").open("w") as stream:
            for key in selected:
                scene, obj, part = key.rsplit("_", 2)
                row = dict(key=key, scene=scene, object_id=int(obj), part_id=int(part),
                           image=images[scene], prompt=prompts[key], boxes=boxes[key])
                print(json.dumps(row, allow_nan=False), file=stream)
        summary = dict(image_scenes=len(images), offset=offset, matched_samples=len(selected),
                       usable_scenes=len({k.partition("_")[0] for k in selected}),
                       empty_positive=sum(not v for v in boxes.values()),
                       unmatched_keys=len(prompts.keys() ^ boxes.keys()))
        (stage / "summary.json").write_text(json.dumps(summary, indent=2))
        stage.rename(out)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, default=Path("datasets/Grasp-Anything-pp"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenes", type=int, required=True)
    p.add_argument("--scene-offset", type=int, default=0)
    a = p.parse_args()
    prepare(a.archives, a.out, a.scenes, a.scene_offset)
