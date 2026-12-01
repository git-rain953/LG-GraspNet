"""Train the three LoRA branches, dense grasp decoder and online candidate ranker together."""
import argparse
import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path
from time import monotonic

from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, default_collate

from .data import GraspAnythingPP, inputs, targets
from .finetuning import distribute_blocks
from .joint_model import JointGraspNet, proposal_labels, ranking_terms
from .objective import grasp_loss
from .official_checkpoint import barrier, parameters, restore, save, write_json
from .runtime import INPUT_KEYS, ROOT
from .train_official import GlobalBatches, lr_at, prune_uncommitted_metrics, utc


ARCHITECTURE = "lg-graspnet-joint-rank-v1"


class JointData(GraspAnythingPP):
    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.manifest.parent / row["image"]) as image:
            size = image.size
            item = inputs(image, row["prompt"])
            item["target"], item["valid"] = targets(row["boxes"], *size)
        item["key"] = row["key"]
        return item, size, row["boxes"]


def collate_joint(items):
    # Rectangles stay in original coordinates and can have different cardinalities.
    samples, sizes, boxes = zip(*items)
    return default_collate(samples), sizes, boxes


def global_sum(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor


def append_json(path, entry):
    with path.open("a") as stream:
        print(json.dumps(entry, allow_nan=False), file=stream)


def export_portable(run, model, config, step, filename, rank):
    if rank == 0:
        weights = {k.replace("._checkpoint_wrapped_module.", "."): p.detach().cpu()
                   for k, p in parameters(model).items()}
        if not any(k.startswith("ranker.") for k in weights):
            raise ValueError("Joint export has no ranker weights")
        tmp = run / (filename + ".tmp")
        torch.save(dict(trainable_state=weights, mode="lora_joint", activation_checkpoint=True,
                        architecture=ARCHITECTURE, step=step, config=config), tmp)
        tmp.replace(run / filename)
    barrier()


def group_parameters(model):
    groups = {key: [] for key in ("clip_visual", "clip_text", "dino", "decoder", "ranker")}
    for name, param in parameters(model).items():
        if name.startswith("encoders.clip.visual."):
            group = "clip_visual"
        elif name.startswith("encoders.clip."):
            group = "clip_text"
        elif name.startswith("encoders.dino."):
            group = "dino"
        else:
            group = name.split(".", 1)[0]
        groups[group].append(param)
    if not all(groups.values()):
        raise ValueError("Expected all three LoRA branches, decoder and ranker")
    return groups


def gradient_norms(groups):
    result = {}
    for group, params in groups.items():
        gradients = [p.grad.detach() for p in params if p.grad is not None]
        if len(gradients) != len(params):
            raise RuntimeError(f"{group} has disconnected trainable parameters")
        # The optimizer and all_reduce work on the total joint-loss gradient.
        result[group] = float(torch.linalg.vector_norm(
            torch.stack([g.norm(dtype=torch.float32) for g in gradients])))
    return result


def training_config(args, world, train_path, dataset):
    audit = json.loads((args.data / "split_audit.json").read_text())
    actual = hashlib.sha256(train_path.read_bytes()).hexdigest()
    expected = audit["splits"]["train_seen"]
    if actual != expected["manifest_sha256"] or len(dataset) != expected["samples"]:
        raise ValueError("Official training manifest does not match its audit")
    return dict(architecture=ARCHITECTURE, mode="lora_joint", seed=args.seed,
                manifest_sha256=actual, official_commit=audit["source_commit"],
                initialization="pretrained CLIP and DINOv3; fresh all-branch LoRA, decoder, ranker",
                lora_branch="all", lora_rank=8, lora_alpha=16, steps=args.steps,
                world_size=world, global_batch=args.batch, local_batch=args.batch // world,
                batches_per_epoch=len(dataset) // args.batch, train_samples=len(dataset),
                peak_lr=args.lr, optimizer="fused AdamW", weight_decay=1e-4, grad_clip=1.,
                warmup_steps=max(1, round(.05 * args.steps)), schedule="linear warmup, cosine to 1% of peak",
                rank_weight=args.rank_weight, rank_warmup=args.rank_warmup, rank_k=5, rank_radius=32,
                ranking_loss="BCE mean over candidates plus softplus mean over positive-negative ordered pairs",
                ranking_labels="integer-pixel rotated IoU > 0.25, angle error <= 30 degrees",
                precision="bf16 autocast", accumulation=1, activation_checkpoint=True,
                parallel="DDP" if world > 1 else "single")


def audit_batch(run, keys, sampler, rank, world, step):
    stripes = [None] * world
    if world > 1:
        dist.all_gather_object(stripes, keys)
    else:
        stripes[0] = keys
    ordered = [key for ranks in zip(*stripes) for key in ranks]
    if len(ordered) != len(set(ordered)) or len(ordered) != sampler:
        raise ValueError("Unexpected samples in the first global batch")
    if rank == 0:
        append_json(run / "batch_audit.jsonl", dict(step=step, global_batch=len(ordered),
                    per_rank=[len(x) for x in stripes], keys_sha256=hashlib.sha256(
                        "\n".join(ordered).encode()).hexdigest()))


def train(args):
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    if (min(args.steps, args.batch, args.save_every, args.rank_warmup) < 1 or
            args.batch % world or args.workers < 0 or args.rank_weight <= 0 or args.lr <= 0):
        raise ValueError("Invalid training arguments")
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("This run requires bf16 autocast")
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=12))
    run = args.out.resolve()
    run.mkdir(parents=True, exist_ok=True)
    manifest = args.data / "train_seen.jsonl"
    dataset = JointData(manifest)
    config = training_config(args, world, manifest, dataset)
    bpe = config["batches_per_epoch"]
    if not bpe:
        raise ValueError("Training set is smaller than one global batch")
    if rank == 0:
        cfg = run / "config.json"
        if cfg.exists() and json.loads(cfg.read_text()) != config:
            raise ValueError("Run configuration differs")
        write_json(cfg, config)
    barrier()
    torch.manual_seed(args.seed)
    model = distribute_blocks(JointGraspNet(ROOT / "checkpoints"), device, True, False)
    if world > 1:
        model = DDP(model, device_ids=[device.index], gradient_as_bucket_view=True, broadcast_buffers=False)
    model.train()
    groups = group_parameters(model)
    optimizer = torch.optim.AdamW(parameters(model).values(), lr=args.lr, weight_decay=1e-4, fused=True)
    torch.manual_seed(args.seed + rank)
    start = restore(run, model, optimizer, config, rank, device)
    limit = min(args.stop_after if args.stop_after is not None else args.steps, args.steps)
    if not 0 < limit or limit < start:
        raise ValueError("Invalid step limit for the current checkpoint")
    if rank == 0:
        for filename in ("metrics.jsonl", "batch_audit.jsonl", "gradient_audit.jsonl"):
            prune_uncommitted_metrics(run / filename, start)
        init = dict(utc=utc(), resumed_step=start, phase_limit=limit, target=args.steps, world_size=world,
                    per_group_trainable_parameters={k:sum(t.numel() for t in params) for k,params in groups.items()})
        append_json(run / "starts.jsonl", init)
        write_json(run / "status.json", dict(state="running", step=start, **init))
        print(json.dumps(init), flush=True)
    epoch = -1
    last_log_time, last_log_step = monotonic(), start
    window = torch.zeros(5, dtype=torch.long, device=device)
    for step in range(start + 1, limit + 1):
        current, offset = divmod(step - 1, bpe)
        if current != epoch:
            epoch = current
            sampler = GlobalBatches(len(dataset), args.batch, args.seed, epoch, offset, world, rank)
            options = dict(num_workers=args.workers, pin_memory=True, collate_fn=collate_joint,
                           generator=torch.Generator().manual_seed(args.seed + epoch))
            if args.workers:
                options["prefetch_factor"] = 1
            batches = iter(DataLoader(dataset, batch_sampler=sampler, **options))
        batch, sizes, rectangles = next(batches)
        if step == start + 1:
            audit_batch(run, batch["key"], args.batch, rank, world, step)
        rate = lr_at(step, args.steps, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        tensors = [batch[k].to(device, non_blocking=True) for k in INPUT_KEYS]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            maps, centers, scores = model(*tensors, sizes)
        gold = proposal_labels(maps, centers, sizes, rectangles)
        dense_target = batch["target"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        dense = grasp_loss(maps, dense_target, valid)
        bce, pair_sum, pair_count = ranking_terms(scores, gold)
        local_pixels = (dense_target[:, :1].bool() & valid).sum().float()
        pixels, pairs = global_sum(torch.stack((local_pixels, pair_count.float()))).unbind()
        # DDP averages gradients. The dense objective, BCE and pair objective
        # each have their own denominator in the global batch.
        dense_scale = world * local_pixels / pixels.clamp_min(1)
        pair = pair_sum * (world / pairs.clamp_min(1))
        ranking = bce + pair
        rank_weight = args.rank_weight * min(step / args.rank_warmup, 1.)
        loss = dense["total"] * dense_scale + rank_weight * ranking
        loss.backward()
        audit_gradient = step <= 2 or step == start + 1
        if rank == 0 and audit_gradient:
            norms = gradient_norms(groups)
            append_json(run / "gradient_audit.jsonl", dict(step=step, joint_loss_grad_norms_pre_clip=norms))
        norm = torch.nn.utils.clip_grad_norm_(parameters(model).values(), 1., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            top1 = gold[:, 0]
            any_good = gold.any(1)
            ranked = gold.gather(1, scores.argmax(1, keepdim=True)).squeeze(1)
            window += torch.stack((torch.ones_like(top1).sum(), top1.sum(), any_good.sum(),
                                   (~top1 & any_good).sum(), ranked.sum()))
        if step <= 5 or step == start + 1 or step % 25 == 0 or step == limit:
            metric = torch.stack([loss.detach(), dense["total"].detach() * dense_scale,
                                  dense["quality"].detach() * dense_scale, dense["angle"].detach() * dense_scale,
                                  dense["size"].detach() * dense_scale, ranking.detach(), bce.detach(),
                                  pair.detach(), rank_weight * ranking.detach()])
            metric = global_sum(metric) / world
            counts = global_sum(window.clone()).tolist()
            window.zero_()
            memory = torch.tensor([torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)],
                                  dtype=torch.long, device=device)
            if world > 1:
                dist.all_reduce(memory, op=dist.ReduceOp.MAX)
            if rank == 0:
                samples, first, covered, rescued, reranked = counts
                names = ("total", "dense", "quality", "angle", "size", "ranking", "rank_bce", "rank_pair", "weighted_ranking")
                now = monotonic()
                entry = dict(step=step, epoch=epoch + 1, utc=utc(), lr=rate, rank_weight=rank_weight,
                             loss=dict(zip(names, metric.tolist())), grad_norm=float(norm),
                             seconds_per_step=(now - last_log_time) / (step - last_log_step),
                             max_memory_allocated_bytes=int(memory[0]), max_memory_reserved_bytes=int(memory[1]),
                             candidate_window=dict(samples=samples, top1=first, top5=covered, correctable=rescued,
                                                   all_negative=samples-covered, ranked_top1=reranked,
                                                   top1_rate=first/samples, top5_rate=covered/samples,
                                                   correctable_rate=rescued/samples, all_negative_rate=(samples-covered)/samples))
                append_json(run / "metrics.jsonl", entry)
                write_json(run / "status.json", dict(**entry, state="running", target=args.steps, resumed_step=start))
                print(json.dumps(entry, allow_nan=False), flush=True)
                last_log_time, last_log_step = now, step
        del maps, scores, centers, gold, dense_target, valid, dense, batch, tensors, loss, ranking, pair, pair_sum, bce
        if step == 2 or step % args.save_every == 0 or step == limit:
            save(run, model, optimizer, step, config, rank)
        if step == 2:
            export_portable(run, model, config, step, "smoke_step000002.pt", rank)
    if limit == args.steps:
        export_portable(run, model, config, limit, "final.pt", rank)
    if rank == 0:
        write_json(run / "status.json", dict(state="complete" if limit == args.steps else "checkpointed",
                   step=limit, target=args.steps, resumed_step=start, utc=utc()))
    barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/grasp_pp_lgd_501904d")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank-weight", type=float, default=.1)
    parser.add_argument("--rank-warmup", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--stop-after", type=int)
    train(parser.parse_args())
