"""Evaluate fixed two-view grasp selection rules on the scene-disjoint Seen development set."""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image
import torch
from torch.utils.data import default_collate

from lg_graspnet.data import inputs, decode
from lg_graspnet.finetuning import LowRank
from lg_graspnet.joint_model import load_joint
from lg_graspnet.runtime import INPUT_KEYS, load_for_inference
from lg_graspnet.train_candidate_ranker import pixel_labels


def merge(primary, other):
    # Two equal votes for location. Keep a coherent grasp from the more confident view at that pixel.
    prefer_other = other["quality_logits"] > primary["quality_logits"]
    return {k: (v + other[k]) * .5 if k == "quality_logits" else torch.where(prefer_other, other[k], v)
            for k, v in primary.items()}


def unmirror(maps):
    restored = {k: v.flip((-1,)) for k, v in maps.items()}
    restored["angle"][:, 1].neg_()
    return restored


def midpoint_model(old, joint):
    """Average decoder parameters, and average each effective LoRA update exactly at rank 16."""
    other_decoder = dict(joint.decoder.named_parameters())
    assert set(dict(old.decoder.named_parameters())) == set(other_decoder)
    for name, param in old.decoder.named_parameters():
        param.lerp_(other_decoder[name], .5)
    b = {n:m for n,m in joint.encoders.named_modules() if isinstance(m, LowRank)}
    a = {n:m for n,m in old.encoders.named_modules() if isinstance(m, LowRank)}
    assert len(a) > 0 and set(a) == set(b)
    for name, layer in a.items():
        other = b[name]
        assert layer.scale == other.scale
        # scale * [U1/2, U2/2] @ [D1; D2] has no cross terms.
        down = torch.cat([layer.down.weight, other.down.weight], dim=0)
        up = torch.cat([layer.up.weight * .5, other.up.weight * .5], dim=1)
        layer.down.weight = torch.nn.Parameter(down, requires_grad=False)
        layer.up.weight = torch.nn.Parameter(up, requires_grad=False)
        layer.down.out_features = layer.up.in_features = down.size(0)
    return len(a)


@torch.inference_mode()
def run(split_name="dev_seen"):
    root = Path.cwd()
    run = root / "runs/joint_rank_lora_6gpu_20261128_1750"
    previous = root / "runs/lora_opt_20261128"
    official = split_name != "dev_seen"
    interpolate = "--midpoint" in sys.argv[1:]
    if official and (not interpolate or split_name not in ("test_seen", "test_unseen")):
        raise ValueError("Official evaluation only accepts the fixed development-selected midpoint")
    dev = previous / "data" / (split_name + ".jsonl")
    expected = json.loads((previous / "data/dataset_ready.json").read_text())["splits"][split_name]
    sha = hashlib.sha256(dev.read_bytes()).hexdigest()
    assert sha == expected["manifest_sha256"]
    rows = [json.loads(l) for l in dev.open()]
    assert len(rows) == expected["rows"] and not any(re.search(
             r"\b(left|right|leftmost|rightmost|clockwise|counterclockwise|anticlockwise|east|west)\b",
             r["prompt"], flags=re.I) for r in rows)
    device = torch.device("cuda:0")
    joint, bf, jc = load_joint(run / "final.pt", root / "checkpoints", device)
    old, bo, oc = load_for_inference(root / "runs/official_30k_20261126_031737/lora/final.pt",
                                    root / "checkpoints", device)
    assert bf and bo and jc["step"] == oc["step"] == 30000 and oc["mode"] == "lora"
    adapters = midpoint_model(old, joint) if interpolate else None
    names = ("joint_off", "weight_midpoint") if interpolate else ("joint_off", "joint_hflip", "original", "two_checkpoints")
    flags = {n: [] for n in names}
    predictions = []
    for offset in range(0, len(rows), 12):
        chunk = rows[offset:offset+12]
        batch, sizes = [], []
        for r in chunk:
            with Image.open(dev.parent / r["image"]) as im:
                batch.append(inputs(im, r["prompt"]))
                sizes.append(im.size)
        assert all(w == h == 416 for w, h in sizes)
        inp = default_collate(batch)
        clip, dino, tokens = (inp[k].to(device) for k in INPUT_KEYS)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            native = joint.decoder(*joint.encoders(clip, dino, tokens))
            base = old(clip, dino, tokens)
            if not interpolate:
                mirror = joint.decoder(*joint.encoders(clip.flip((-1,)), dino.flip((-1,)), tokens))
        options = (native, base) if interpolate else (native, merge(native, unmirror(mirror)), base, merge(native, base))
        if not all(torch.isfinite(v).all() for option in options for v in option.values()):
            raise ValueError("Nonfinite prediction")
        for i, row in enumerate(chunk):
            boxes = [decode(option, i, *sizes[i])["box_xywh_theta_deg"] for option in options]
            for name, ok in zip(names, pixel_labels(boxes, row["boxes"])):
                flags[name].append(bool(ok))
            if official:
                predictions.append(dict(key=row["key"], scene=row["scene"], box=boxes[-1],
                                         success=flags["weight_midpoint"][-1]))
        if offset % 240 == 0:
            print(f"Processed {min(offset+12,len(rows))}/{len(rows)}", file=sys.stderr, flush=True)
    if official:
        stored = [json.loads(l) for l in (run/"eval"/split_name/"predictions.jsonl").open()]
        assert [(r["key"], r["scene"]) for r in stored] == [(r["key"], r["scene"]) for r in rows]
        assert [r["joint_off"]["success"] for r in stored] == flags["joint_off"]
    else:
        a_run = [json.loads(l) for l in (previous / "ranker/dev_predictions.jsonl").open()]
        assert [r["key"] for r in a_run] == [r["key"] for r in rows]
        if not interpolate:
            assert flags["original"] == [r["baseline_success"] for r in a_run]
    scenes = sorted({r["scene"] for r in rows})
    idx = {s: i for i, s in enumerate(scenes)}
    ids = np.array([idx[r["scene"]] for r in rows])
    scene_n = np.bincount(ids)
    baseline = np.asarray(flags["joint_off"])
    result = {}
    for name in names:
        current = np.asarray(flags[name])
        counts = np.bincount(ids, weights=current.astype(int)-baseline.astype(int))
        rng = np.random.default_rng(42)
        boots = []
        for _ in range(40):
            sampled = rng.integers(len(scenes), size=(500,len(scenes)))
            boots.extend(100*counts[sampled].sum(1)/scene_n[sampled].sum(1))
        gains = int((current & ~baseline).sum())
        losses = int((baseline & ~current).sum())
        result[name] = dict(successes=int(current.sum()), total=len(rows),
               rate_pct=100*float(current.mean()), gained_vs_joint_off=gains, lost_vs_joint_off=losses,
               delta_pp_vs_joint_off=100*(gains-losses)/len(rows),
               paired_scene_bootstrap_95_pp=np.quantile(boots,[.025,.975]).tolist())
    item = dict(split=split_name if official else "independent_seen_dev", manifest_sha256=sha, scenes=len(scenes),
         weights_step=30000, rule=("decoder parameter midpoint and exact average effective LoRA updates, "
         "one backbone pass, no ranker" if interpolate else "mean raw quality logits; per-pixel geometry "
         "from higher raw quality; horizontal inverse changes sine sign only; no ranker; no threshold tuning"),
         adapter_layers=adapters, original_flags_reproduced=None if interpolate else len(rows), metrics=result)
    if official:
        item.update(joint_off_flags_reproduced=len(rows), predictions=predictions)
    return item


if __name__ == "__main__":
    if "--official" in sys.argv:
        print(json.dumps({s:run(s) for s in ("test_seen", "test_unseen")}))
    else:
        print(json.dumps(run()))
