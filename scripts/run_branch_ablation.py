"""Run one two-GPU LoRA ablation through training, restart and both test splits."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid


campaign = Path(__file__).resolve().parent
project = campaign.parent.parent
branch = sys.argv[1]
job = json.loads((campaign / "jobs.json").read_text())[branch]
run = campaign / branch
run.mkdir(exist_ok=True)
os.chdir(project)
lock = (run / "supervisor.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
python = str(project / ".venv/bin/python")
baseline = project / "runs/official_30k_20261126_031737/lora"
data = project / "datasets/grasp_pp_lgd_501904d"


def read(path):
    return json.loads(path.read_text())


def write(path, doc):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False))
    tmp.replace(path)


def status(state, **extra):
    write(run / "workflow.json", dict(state=state, branch=branch, utc=datetime.now(timezone.utc).isoformat(),
                                      supervisor_pid=os.getpid(), **extra))


def saved():
    path = run / "latest.json"
    return read(path)["step"] if path.is_file() else 0


def wait_for_cards(cards):
    while True:
        busy = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader,nounits"], text=True)
        if not set(cards).intersection(busy.splitlines()):
            return
        time.sleep(20)


def launch(command, cards, log):
    wait_for_cards(cards)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(cards), HF_HUB_OFFLINE="1", PYTHONPATH=str(project),
               OMP_NUM_THREADS="3", MKL_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false",
               PYTORCH_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1")
    with log.open("a", buffering=1) as stream:
        print(datetime.now(timezone.utc).isoformat(), command, file=stream, flush=True)
        return subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode


def check_parameters(folder):
    import torch
    conf = read(run / "config.json")
    original = read(baseline / "config.json")
    ignored = {"world_size", "local_batch", "lora_branch"}
    assert {k:v for k,v in conf.items() if k not in ignored} == {k:v for k,v in original.items() if k not in ignored}
    assert conf["lora_branch"] == branch and conf["world_size"] == 2 and conf["local_batch"] == 24
    raw = torch.load(folder / "state_0.pt", weights_only=True, mmap=True, map_location="cpu")["weights"]
    counts = {"clip_visual":0,"clip_text":0,"dino":0,"decoder":0}
    adapted = nonzero = 0
    for key, tensor in raw.items():
        name = key.replace("._checkpoint_wrapped_module.", ".")
        if name.startswith("decoder."):
            group = "decoder"
        else:
            assert "adapter." in name and name.endswith((".up.weight", ".down.weight")), name
            if name.startswith("encoders.dino."):
                group = "dino"
            elif name.startswith("encoders.clip.visual."):
                group = "clip_visual"
            else:
                assert name.startswith("encoders.clip.transformer."), name
                group = "clip_text"
            if name.endswith(".up.weight"):
                adapted += 1
                nonzero += int(tensor.count_nonzero().item() > 0)
        counts[group] += tensor.numel()
    expected = {"clip_visual":786432, "clip_text":294912, "dino":1310720}
    assert counts["decoder"] == 10220485 and counts[branch] == expected[branch]
    assert sum(counts.values()) == 10220485 + expected[branch] and nonzero == adapted > 0
    first = json.loads((run / "batch_audit.jsonl").read_text().splitlines()[0])
    assert first == json.loads((baseline / "batch_audit.jsonl").read_text().splitlines()[0])
    write(run / "parameters.json", dict(counts=counts, verified_step=read(folder/"metadata.json")["step"],
                                        updated_adapters=nonzero, first_batch=first))


def train():
    failures = 0
    while saved() < 30000 or not (run / "final.pt").is_file():
        start = saved()
        status("training", resume_step=start, gpu_indices=job["gpu_indices"])
        cmd = [python, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", "--module",
               "lg_graspnet.train_official", "--mode", "lora", "--lora-branch", branch,
               "--out", str(run), "--batch", "48", "--steps", "30000", "--save-every", "500"]
        if start < 2:
            cmd += ["--stop-after", "2"]
        rc = launch(cmd, job["gpu_uuids"], run / "train.log")
        step = saved()
        if step >= 2 and not (run / "parameters.json").is_file():
            check_parameters(run / "checkpoints" / f"step_{step:06d}")
        if not rc and (step > start or (step == 30000 and (run / "final.pt").is_file())):
            failures = 0
            continue
        failures = 1 if step > start else failures + 1
        status("training_retry", resume_step=step, exit_code=rc, failures=failures)
        if failures >= 3:
            raise RuntimeError(f"Training failed at checkpoint {step}; inspect train.log")
        time.sleep(15)


def evaluate(split, card):
    out = run / split
    for attempt in range(3):
        if (out / "summary.json").is_file():
            break
        work = run / (split + ".attempt_" + uuid.uuid4().hex[:8])
        command = [python, "-u", "-m", "lg_graspnet.evaluate_official", "--mode", "lora",
                   "--lora-branch", branch, "--split", split, "--weights", str(run / "final.pt"),
                   "--out", str(work), "--batch", "12"]
        if launch(command, [card], run / (split + ".log")) == 0:
            work.rename(out)
            break
    summary = read(out / "summary.json")
    manifest = data / (split + ".jsonl")
    truth = [json.loads(l)["key"] for l in manifest.read_text().splitlines()]
    preds = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
    assert summary["step"] == 30000 and summary["lora_branch"] == branch and summary["split"] == split
    assert summary["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert [p["key"] for p in preds] == truth and len(truth) == len(set(truth)) == summary["samples"]
    assert len(truth) == {"test_seen":1376, "test_unseen":601}[split]
    assert sum(p["success"] for p in preds) == summary["successes"]
    return summary


def main():
    train()
    assert read(run / "status.json")["state"] == "complete" and saved() == 30000
    status("evaluating", gpu_indices=job["gpu_indices"])
    splits = ("test_seen", "test_unseen")
    with ThreadPoolExecutor(max_workers=2) as pool:
        scores = dict(zip(splits, pool.map(evaluate, splits, job["gpu_uuids"])))
    s,u = (scores[k]["success_rate"] for k in splits)
    scores["H"] = 2*s*u/(s+u) if s+u else 0.
    write(run / "results.json", scores)
    status("complete", step=30000, H=scores["H"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        status("failed", checkpoint=saved(), error=repr(exc))
        raise
