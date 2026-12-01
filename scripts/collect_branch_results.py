"""Check the three branches and write a comparable results table on completion."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from time import sleep


root = Path(__file__).resolve().parent
control = root.parent / "official_30k_20261126_031737"
branches = ["clip_visual", "clip_text", "dino"]
test_splits = ["test_seen", "test_unseen"]


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    temporary.replace(path)


def collect():
    refs = read(control/"eval_top1_20261127_134339"/"results.json")["results"]
    jobs = read(root/"jobs.json")
    rows = {}
    for branch in branches:
        run = root/branch
        assert read(run/"workflow.json")["state"] == "complete"
        assert read(run/"status.json")["step"] == read(run/"latest.json")["step"] == 30000
        assert (run/"final.pt").stat().st_size > 0
        cfg = read(run/"config.json")
        assert cfg["lora_branch"] == branch and cfg["global_batch"] == 48 and cfg["world_size"] == 2
        subset = read(run/"results.json")
        row = dict(step=30000, gpu_indices=jobs[branch]["gpu_indices"], parameters=read(run/"parameters.json")["counts"])
        for split in test_splits:
            score = subset[split]
            reference = refs["lora"][split]
            assert score["manifest_sha256"] == reference["manifest_sha256"] and score["samples"] == reference["samples"]
            records = [json.loads(l) for l in (run/split/"predictions.jsonl").read_text().splitlines()]
            baseline = control/"eval_top1_20261127_134339"/("lora_"+split)/"predictions.jsonl"
            reference_keys = [json.loads(l)["key"] for l in baseline.read_text().splitlines()]
            assert [p["key"] for p in records] == reference_keys
            assert sum(p["pixel_iou"]>.25 for p in records) == score["successes"]
            assert math.isclose(score["success_rate"],score["successes"]/len(records))
            row[split] = {key: score[key] for key in ["samples","successes","success_rate","area_successes","area_success_rate","manifest_sha256"]}
        row["H"] = subset["H"]
        rows[branch] = row
    write(root/"results.json",dict(completed_utc=datetime.now(timezone.utc).isoformat(),
          campaign=str(root),results=rows,controls={k:refs[k] for k in ("frozen","lora")}))


if __name__ == "__main__":
    while True:
        states = {}
        for branch in branches:
            flow = root/branch/"workflow.json"
            states[branch] = read(flow)["state"] if flow.is_file() else "starting"
        if all(s == "complete" for s in states.values()):
            collect()
            break
        if "failed" in states.values():
            print("Branch needs attention:", states, flush=True)
        sleep(55)
