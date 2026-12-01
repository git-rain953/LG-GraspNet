"""Compare dev-selected and, when different, best-trained variants against the same baseline."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from run_experiment import DEVICES, EXPECTED_WEIGHTS, PROJECT, RUN, WEIGHTS, digest

# CUDA is initialized only for the optional part-head evaluation.
os.environ["CUDA_VISIBLE_DEVICES"] = DEVICES["part"]
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
sys.path.insert(0, str(PROJECT))
import torch
from lg_graspnet import train_candidate_ranker as rank
from lg_graspnet import train_part_localizer as part
from lg_graspnet.runtime import load_for_inference

SPLITS = ("test_seen", "test_unseen")
BASE = PROJECT / "runs/official_30k_20261126_031737/eval_top1_20261127_134339"
MANIFEST = {s: RUN / "data" / (s + ".jsonl") for s in SPLITS}


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def await_runs(wait):
    while True:
        phases = {}
        for variant in ("ranker", "part"):
            path = RUN / "logs" / (variant + "_process.json")
            phases[variant] = read(path)["phase"] if path.exists() else "pending"
        if "failed" in phases.values():
            raise RuntimeError(f"Training supervisor reported a failure: {phases}")
        if all(value == "finished" for value in phases.values()):
            for variant in phases:
                require(read(RUN / variant / "status.json")["phase"] == "complete", variant + " incomplete")
            return
        if not wait:
            raise RuntimeError(f"Runs incomplete: {phases}")
        time.sleep(30)


def paired(path, stats, split, rows, base_flags=None):
    keys, flags, boxes = [], [], []
    with path.open() as stream:
        for line in stream:
            result = json.loads(line)
            require(isinstance(result["success"], bool), f"Invalid flag in {path}")
            keys.append((result["key"], result["scene"]))
            flags.append(result["success"])
            boxes.append(result["box"])
    require(keys == [(r["key"], r["scene"]) for r in rows], f"Key/scene/order mismatch in {path}")
    require(stats["manifest_sha256"] == digest(MANIFEST[split]) and
            len(rows) == stats["samples"] and sum(flags) == stats["successes"] and
            math.isclose(sum(flags)/len(rows), stats["success_rate"]),
            f"Count/hash/rate mismatch for {path}")
    for row, box, flag in zip(rows, boxes, flags):
        require(len(box) == 5 and all(math.isfinite(v) for v in box) and
                rank.pixel_labels([box], row["boxes"])[0] == flag,
                f"Flag/geometry mismatch for {row['key']} in {path}")
    if base_flags is None:
        return flags
    gained = sum(a and not b for a,b in zip(flags, base_flags))
    lost = sum(b and not a for a,b in zip(flags, base_flags))
    return dict(samples=len(rows), successes=sum(flags), success_rate=sum(flags)/len(rows),
                gained=gained, lost=lost, net=gained-lost, delta_pp=100*(gained-lost)/len(rows),
                manifest_sha256=stats["manifest_sha256"], predictions_sha256=digest(path))


def cached_test(split, rows):
    folder = RUN / "ranker/cache" / split
    meta = read(folder / "metadata.json")
    require(meta["weights_sha256"] == EXPECTED_WEIGHTS and meta["manifest_sha256"] == digest(MANIFEST[split])
            and meta["rows"] == len(rows), "Cache provenance differs for " + split)
    count = meta["per_chunk"]
    files = [folder / f"{i:06d}_{min(i+count, len(rows)):06d}.pt" for i in range(0, len(rows), count)]
    require(set(files) == set(folder.glob("*.pt")), "Missing or unexpected test cache shard")
    data = rank.cache_tensors(files)
    require(all(len(t) == len(rows) for t in data.values()), "Invalid cache lengths")
    return data


def wait_gpu(wait):
    while True:
        cmd = ["nvidia-smi", "-i", DEVICES["part"]]
        procs = subprocess.check_output(cmd + ["--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                        text=True).strip()
        memory = int(subprocess.check_output(cmd + ["--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                             text=True).strip())
        if not procs and memory < 512:
            return
        if not wait:
            raise RuntimeError(f"Part experiment GPU in use, UUID={DEVICES['part']}")
        time.sleep(30)


def supplementary(variant, step, rows, config, wait):
    weights = RUN / variant / "best_trained.pt"
    destination = RUN / "supplementary" / variant
    identity = dict(variant=variant, step=step, checkpoint_sha256=digest(weights),
                    base_sha256=EXPECTED_WEIGHTS, manifests={s:digest(MANIFEST[s]) for s in SPLITS})
    require(step > 0, "Best trained checkpoint must have a positive epoch or step")
    if destination.exists():
        require(read(destination / "identity.json") == identity, "Inconsistent supplementary report")
        return destination
    destination.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        output = Path(scratch) / "complete"
        output.mkdir()
        saved = torch.load(weights, weights_only=True, map_location="cpu")
        if variant == "ranker":
            require(saved["epoch"] == step, "Best trained ranker checkpoint epoch mismatch")
            scorer = rank.Ranker().eval()
            scorer.load_state_dict(saved["model"])
            for s in SPLITS:
                data = cached_test(s, rows[s])
                stats, idx, scores = rank.assess(scorer, data, "cpu")
                rank.write_predictions(output / (s + ".predictions.jsonl"), rows[s], data, idx, scores)
                rank.atomic_json(output / (s + ".json"), dict(**stats, manifest_sha256=identity["manifests"][s]))
        else:
            require(saved["step"] == step, "Best trained part checkpoint step mismatch")
            wait_gpu(wait)
            device = torch.device("cuda:0")
            base, bf16, source = load_for_inference(WEIGHTS, PROJECT / "checkpoints", device)
            require(source["mode"] == "lora" and source["step"] == 30000 and
                    source["config"].get("lora_branch", "all") == "all", "Unexpected source model")
            head = part.PartDecoder(base.decoder).to(device)
            head.load_state_dict(saved["head"])
            args = SimpleNamespace(out=output, steps=config["steps"], eval_batch=config["eval_batch"], workers=0)
            for s in SPLITS:
                part.evaluate(base.encoders, head, part.PartData(MANIFEST[s]), device, bf16, args, s, step)
            part.update_status(output, "complete", step=step)
        rank.atomic_json(output / "identity.json", identity)
        output.rename(destination)
    return destination


def compare(wait):
    await_runs(wait)
    torch.set_num_threads(2)
    require(digest(WEIGHTS) == EXPECTED_WEIGHTS, "Source weights changed")
    meta = {v:read(RUN/v/"results.json") for v in ("ranker","part")}
    cfg = {v:read(RUN/v/"config.json") for v in meta}
    rows = {s:rank.read_rows(MANIFEST[s]) for s in SPLITS}
    baseline = {}
    base_flags = {}
    for s in SPLITS:
        folder = BASE / ("lora_" + s)
        stats = read(folder / "summary.json")
        require(stats["step"] == 30000 and stats["mode"] == "lora" and
                Path(stats["weights"]).resolve() == WEIGHTS.resolve(), "Baseline checkpoint mismatch")
        flags = paired(folder/"predictions.jsonl", stats, s, rows[s])
        base_flags[s] = flags
        baseline[s] = dict(samples=len(flags),successes=sum(flags),success_rate=sum(flags)/len(flags),
                           manifest_sha256=digest(MANIFEST[s]), predictions_sha256=digest(folder/"predictions.jsonl"))
    result = {"baseline": {"splits": baseline}, "base_sha256": EXPECTED_WEIGHTS}
    for variant, report in meta.items():
        conf = cfg[variant]
        require(conf["weights_sha256"] == EXPECTED_WEIGHTS, "Training checkpoint checksum mismatch")
        if variant == "ranker":
            require((RUN/variant/f"epoch_{conf['epochs']:03d}.json").is_file() and
                    report["source_sha256"] == EXPECTED_WEIGHTS, "Incomplete ranker run")
            selected, learned = report["selected_epoch"], report["best_trained"]["epoch"]
            metrics = report["splits"]
            pred = {s: RUN/variant/(s+"_predictions.jsonl") for s in SPLITS}
        else:
            require(report["completed_steps"] == conf["steps"], "Incomplete part training")
            selected, learned = report["selected_dev"]["step"], report["best_trained_dev"]["step"]
            metrics = report
            pred = {s: RUN/variant/(s+".predictions.jsonl") for s in SPLITS}
        for s in SPLITS:
            expected = conf["manifests"][s] if variant == "ranker" else conf[s+"_sha256"]
            require(expected == digest(MANIFEST[s]), "Training config/test manifest mismatch")
        result[variant + "_selected"] = {"epoch_or_step":selected, "splits":
            {s:paired(pred[s], metrics[s], s, rows[s], base_flags[s]) for s in SPLITS}}
        if selected == 0:
            require(all(t["gained"] == t["lost"] == 0 for t in result[variant+"_selected"]["splits"].values()),
                    "Step-zero baseline flags differ")
            out = supplementary(variant, learned, rows, conf, wait)
            result[variant+"_best_trained"] = {"epoch_or_step":learned, "splits":
                {s:paired(out/(s+".predictions.jsonl"), read(out/(s+".json")), s, rows[s], base_flags[s])
                 for s in SPLITS}}
        else:
            require(selected == learned, "Selected nonzero checkpoint differs from best trained")
    for report in result.values():
        if isinstance(report, dict) and "splits" in report:
            s, u = [report["splits"][split]["success_rate"] for split in SPLITS]
            report["harmonic_mean"] = 2*s*u/(s+u) if s+u else 0.
    rank.atomic_json(RUN/"comparison.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--wait", action="store_true")
    args = command.parse_args()
    with (RUN/"logs/comparison.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        compare(args.wait)
