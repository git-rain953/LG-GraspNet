"""Prepare a scene-disjoint development set and release-aligned part masks."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .prepare_data import JoinedReader, instruction, rectangles
from .prepare_official import LABELS, read_official


TEMPLATE = re.compile(r"(?:Pick up|Take hold of|Grasp|Hold|Fetch|Grab|Grip|Lift|Take) (.+?) (?:at|by|on) its (.+?)\.")
SEED = 20261128


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def category(prompt):
    match = TEMPLATE.fullmatch(prompt)
    if match is None:
        raise ValueError(f"Unrecognized instruction template: {prompt}")
    return match.group(1)


def joined_images(stack, raw):
    parts = [stack.enter_context((raw / name).open("rb")) for name in ("image_part_aa", "image_part_ab")]
    return stack.enter_context(ZipFile(JoinedReader(parts)))


def development_rows(raw, out, excluded, known_text, n_scenes):
    rng = random.Random(SEED)
    with ExitStack() as stack:
        rgb = joined_images(stack, raw)
        population = sorted(name[6:-4] for name in rgb.namelist()
                            if name.startswith("image/") and name.endswith(".jpg") and name[6:-4] not in excluded)
        if len(population) != len(set(population)):
            raise ValueError("Duplicate source images")
        candidates = rng.sample(population, min(len(population), n_scenes * 5))
        del population
        candidate_set = set(candidates)
        by_scene = defaultdict(list)
        with ZipFile(raw / "grasp_instructions.zip") as archive:
            for entry in archive.infolist():
                name = entry.filename
                if not name.startswith("grasp_instructions/") or not name.endswith(".pkl"):
                    continue
                key = name[len("grasp_instructions/"):-4]
                scene = key.partition("_")[0]
                if scene in candidate_set:
                    prompt = instruction(archive.read(entry))
                    if prompt in known_text:
                        by_scene[scene].append((key, prompt))
        del archive
        print(f"{len(by_scene)} candidate scenes with training-confirmed prompts", flush=True)
        result = []
        used = set()
        (out / "dev_images").mkdir(exist_ok=True)
        with ZipFile(raw / "grasp_label_positive.zip") as labels:
            for scene in candidates:
                if scene not in by_scene:
                    continue
                data = rgb.read(f"image/{scene}.jpg")
                with Image.open(io.BytesIO(data)) as image:
                    image.load()
                    width, height = image.size
                pairs = sorted(by_scene[scene])
                rng.shuffle(pairs)
                kept = 0
                for key, prompt in pairs:
                    try:
                        payload = labels.read(f"grasp_label_positive/{key}.pt")
                    except KeyError:
                        continue
                    boxes = [box for box in rectangles(payload) if 0 <= box[0] < width and 0 <= box[1] < height]
                    if not boxes:
                        continue
                    _, obj, part = key.rsplit("_", 2)
                    result.append(dict(key=key, scene=scene, object_id=int(obj), part_id=int(part),
                                       image=f"dev_images/{scene}.jpg", prompt=prompt, boxes=boxes))
                    kept += 1
                    if kept == 3:
                        break
                if kept:
                    (out / "dev_images" / f"{scene}.jpg").write_bytes(data)
                    used.add(scene)
                if len(used) == n_scenes:
                    break
    if len(used) != n_scenes or used & excluded or len({r["key"] for r in result}) != len(result):
        raise ValueError(f"Invalid development selection, {len(used)} available scenes")
    return result


def extract_masks(raw, out, rows):
    dest = out / "masks"
    dest.mkdir(exist_ok=True)
    sizes = {}
    keys = {}
    for row in rows:
        if row["image"] not in sizes:
            with Image.open(out / row["image"]) as image:
                sizes[row["image"]] = image.size
        keys[row["key"]] = sizes[row["image"]]
    counts = Counter()
    with ZipFile(raw / "part_mask.zip") as masks:
        entries = [(masks.getinfo(f"part_mask/{key}.npy"), key) for key in keys]
        for i, (entry, key) in enumerate(sorted(entries, key=lambda item: item[0].header_offset)):
            mask = np.load(io.BytesIO(masks.read(entry)), allow_pickle=False)
            if mask.ndim != 2 or tuple(reversed(mask.shape)) != keys[key]:
                raise ValueError(f"Mask/image mismatch {key}: {mask.shape}/{keys[key]}")
            values = set(np.unique(mask))
            if not values <= {0, 1} and not values <= {0, 255}:
                raise ValueError(f"Nonbinary part annotation {key}: {values}")
            counts["empty"] += int(not mask.any())
            counts["full"] += int(bool(mask.all()))
            image = Image.fromarray((mask != 0).astype(np.uint8) * 255)
            image.save(dest / f"{key}.png", compress_level=1)
            if (i + 1) % 5000 == 0:
                print(f"Extracted masks {i+1}/{len(entries)}", flush=True)
    return dict(keys=len(keys), **counts)


def prepare(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    original = args.original.resolve()
    (out / "images").symlink_to(original / "images", target_is_directory=True)
    originals = {}
    for label in LABELS:
        filename = f"{label}.jsonl"
        (out / filename).symlink_to(original / filename)
        originals[label] = read_rows(original / filename)
    raw_ids = read_official(args.sources)
    reserved = {name: {oid.partition("_")[0] for oid in ids} for name, ids in raw_ids.items()}
    excluded = set.union(*reserved.values())
    if args.smoke.is_file():
        excluded.update(row["scene"] for row in read_rows(args.smoke))
    train = originals["train_seen"]
    known_cats = {category(r["prompt"]) for r in train}
    unseen_cats = {category(r["prompt"]) for r in originals["test_unseen"]}
    known_text = {r["prompt"] for r in train if category(r["prompt"]) not in unseen_cats}
    dev = development_rows(args.raw, out, excluded, known_text, args.scenes)
    dev_file = out / "dev_seen.jsonl"
    with dev_file.open("w") as stream:
        for row in dev:
            print(json.dumps(row, allow_nan=False), file=stream)
    cats = Counter(category(row["prompt"]) for row in dev)
    dev_scenes = {row["scene"] for row in dev}
    assert set(cats) <= known_cats and not (set(cats) & unseen_cats)
    audit = dict(seed=SEED, dev_rows=len(dev), dev_scenes=len(dev_scenes), dev_distribution_by_target_object=cats,
                 selection="Seeded random released RGB scenes outside all raw official scene IDs and smoke scenes; "
                           "retain exact train-known prompt strings and training target categories absent from unseen; "
                           "at most three seeded-random eligible instructed parts per scene. No model predictions used.",
                 scene_overlap_with_raw_official={s: len(dev_scenes & scenes) for s, scenes in reserved.items()},
                 train_categories=len(known_cats), official_unseen_categories=len(unseen_cats),
                 dev_unseen_category_overlap=sorted(set(cats) & unseen_cats),
                 splits={name: dict(rows=len(rows), scenes=len({row["scene"] for row in rows}),
                                    manifest_sha256=digest(out / f"{name}.jsonl"))
                         for name, rows in {**originals, "dev_seen": dev}.items()})
    (out / "manifests_ready.json").write_text(json.dumps(audit, indent=2))
    print(f"Manifests ready: {len(dev)} dev rows/{len(dev_scenes)} scenes", flush=True)
    audit["part_masks"] = extract_masks(args.raw, out, [row for split in originals.values() for row in split] + dev)
    stage = out / "dataset_ready.tmp"
    stage.write_text(json.dumps(audit, indent=2))
    os.replace(stage, out / "dataset_ready.json")
    print("Dataset ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("datasets/Grasp-Anything-pp"))
    parser.add_argument("--original", type=Path, default=Path("datasets/grasp_pp_lgd_501904d"))
    parser.add_argument("--sources", type=Path, default=Path("datasets/lgd_split_sources_501904d"))
    parser.add_argument("--smoke", type=Path, default=Path("datasets/grasp_pp_smoke_6scenes/samples.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=384)
    prepare(parser.parse_args())
