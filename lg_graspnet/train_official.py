"""Train LG-GraspNet on the official train/seen object list with restartable global steps."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from time import monotonic

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .data import GraspAnythingPP
from .finetuning import LORA_BRANCHES, FineTunedGraspNet, distribute_blocks
from .objective import grasp_loss
from .official_checkpoint import barrier, export, restore, save, write_json
from .runtime import ARCH, ROOT, build, forward_batch


def utc():
    return datetime.now(timezone.utc).isoformat()


class GlobalBatches:
    """One deterministic permutation per epoch, partition each global batch across ranks."""
    def __init__(self,n,batch,seed,epoch,skip,world,rank):
        perm=torch.randperm(n,generator=torch.Generator().manual_seed(seed+epoch))
        rows=perm[:n//batch*batch].reshape(-1,batch)
        self.rows=rows[skip:,rank::world]

    def __iter__(self):
        return (row.tolist() for row in self.rows)

    def __len__(self):
        return len(self.rows)


def lr_at(step, steps, peak):
    warmup=max(1,round(.05*steps))
    if step<=warmup:
        return peak*step/warmup
    fraction=(step-warmup)/(steps-warmup)
    return peak*(.01+.99*(1+math.cos(math.pi*fraction))/2)


def prune_uncommitted_metrics(path,step):
    if not path.exists():
        return
    keep=[]
    with path.open() as f:
        for line in f:
            try:
                if json.loads(line)["step"]<=step: keep.append(line)
            except json.JSONDecodeError:
                break
    tmp=path.with_suffix(".tmp")
    tmp.write_text("".join(keep))
    tmp.replace(path)


def train(args):
    rank=int(os.environ.get("RANK",0)); world=int(os.environ.get("WORLD_SIZE",1))
    device=torch.device("cuda",int(os.environ.get("LOCAL_RANK",0)))
    torch.cuda.set_device(device)
    if world>1:
        dist.init_process_group("nccl",device_id=device,timeout=timedelta(minutes=12))
    if args.batch%world or not torch.cuda.is_bf16_supported():
        raise ValueError("Invalid world size, batch size or device")
    run=args.out.resolve()
    run.mkdir(parents=True,exist_ok=True)
    audit=json.loads((args.data/"split_audit.json").read_text())
    train_path=args.data/"train_seen.jsonl"
    digest=hashlib.sha256(train_path.read_bytes()).hexdigest()
    if digest!=audit["splits"]["train_seen"]["manifest_sha256"]:
        raise ValueError("Official training manifest mismatch")
    data=GraspAnythingPP(train_path)
    if len(data)!=audit["splits"]["train_seen"]["samples"]: raise ValueError("Sample count mismatch")
    bpe=len(data)//args.batch
    if bpe<1: raise ValueError("Training split too small")
    torch.manual_seed(args.seed)
    sharded=args.mode=="full"; recompute=args.mode!="frozen"
    if args.lora_branch != "all" and args.mode != "lora":
        raise ValueError("A branch selector requires LoRA training")
    if sharded and world==1: raise ValueError("Full model requires FSDP workers")
    config=dict(architecture=ARCH,mode=args.mode,steps=args.steps,global_batch=args.batch,world_size=world,
                local_batch=args.batch//world,seed=args.seed,manifest_sha256=digest,official_commit=audit["source_commit"],
                train_samples=len(data),batches_per_epoch=bpe,precision="bf16 autocast",optimizer="fused AdamW",
                peak_lr=args.lr,weight_decay=1e-4,warmup_steps=round(.05*args.steps),schedule="linear warmup, cosine to 1% of peak",
                grad_clip=1.,accumulation=1,activation_checkpoint=recompute,
                parallel="FSDP FULL_SHARD" if sharded else ("DDP" if world>1 else "single"),
                lora_rank=8 if args.mode=="lora" else None,lora_alpha=16 if args.mode=="lora" else None)
    if args.lora_branch != "all":
        config["lora_branch"] = args.lora_branch
    if rank==0:
        configpath=run/"config.json"
        if configpath.exists() and json.loads(configpath.read_text())!=config: raise ValueError("Run configuration mismatch")
        write_json(configpath,config)
    if args.mode=="frozen":
        model,_=build(ROOT/"checkpoints",device)
    else:
        model=distribute_blocks(FineTunedGraspNet(ROOT/"checkpoints", args.mode, lora_branch=args.lora_branch),
                                device,recompute,sharded)
    if world>1 and not sharded:
        model=DDP(model,device_ids=[device.index],gradient_as_bucket_view=True,broadcast_buffers=False)
    model.train()
    optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=1e-4,fused=True)
    torch.manual_seed(args.seed+rank)
    start=restore(run,model,optim,config,rank,device)
    limit=min(args.stop_after or args.steps,args.steps)
    if limit<start: raise ValueError("Requested stop precedes checkpoint")
    if rank==0:
        prune_uncommitted_metrics(run/"metrics.jsonl",start)
        with (run/"starts.jsonl").open("a") as f:
            print(json.dumps(dict(utc=utc(),resumed_step=start,pid=os.getpid(),target=args.steps,phase_limit=limit)),file=f)
        write_json(run/"status.json",dict(state="running",resumed_step=start,step=start,target=args.steps,utc=utc()))
        print(f"{args.mode} starting at {start}, phase limit {limit}, goal {args.steps}",flush=True)
    epoch=-1
    last_log_time=monotonic()
    last_log_step=start
    for step in range(start+1,limit+1):
        current,offset=divmod(step-1,bpe)
        if current!=epoch:
            epoch=current
            sampler=GlobalBatches(len(data),args.batch,args.seed,epoch,offset,world,rank)
            batches=iter(DataLoader(data,batch_sampler=sampler,num_workers=0,
                                    generator=torch.Generator().manual_seed(args.seed+epoch)))
        batch=next(batches)
        if step==start+1:
            keys=[None]*world
            if world>1: dist.all_gather_object(keys,batch["key"])
            else: keys[0]=batch["key"]
            seq=[k for stripe in zip(*keys) for k in stripe]
            if len(seq)!=args.batch or len(set(seq))!=args.batch: raise ValueError("Global batch membership failure")
            if rank==0:
                with (run/"batch_audit.jsonl").open("a") as f:
                    print(json.dumps(dict(step=step,keys_sha256=hashlib.sha256("\n".join(seq).encode()).hexdigest(),
                                          unique_samples=len(set(seq)))),file=f)
        rate=lr_at(step,args.steps,args.lr)
        for group in optim.param_groups: group["lr"]=rate
        optim.zero_grad(set_to_none=True)
        pred=forward_batch(model,batch,device,True)
        labels=batch["target"].to(device); valid=batch["valid"].to(device)
        components=grasp_loss(pred,labels,valid)
        weight=torch.ones((),device=device)
        if world>1:
            local=(labels[:,:1].bool() & valid).sum().float()
            total=local.clone();dist.all_reduce(total)
            weight=local*world/total
        loss=components["total"]*weight
        loss.backward()
        norm=model.clip_grad_norm_(1.) if sharded else torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if not torch.isfinite(norm).item() or not torch.isfinite(loss.detach()).item(): raise FloatingPointError(f"Invalid loss/gradient at {step}")
        optim.step()
        log_now=step<=5 or step==start+1 or step%25==0 or step==limit
        if log_now:
            metric=torch.stack([v.detach()*weight for v in components.values()])
            if world>1:
                dist.all_reduce(metric);metric/=world
            if rank==0:
                now=monotonic()
                entry=dict(step=step,epoch=epoch+1,utc=utc(),loss=dict(zip(components,metric.tolist())),
                           grad_norm=float(norm),lr=rate,seconds_per_step=(now-last_log_time)/(step-last_log_step))
                with (run/"metrics.jsonl").open("a") as f: print(json.dumps(entry,allow_nan=False),file=f)
                write_json(run/"status.json",{**entry,"state":"running","target":args.steps,"resumed_step":start})
                print(json.dumps(entry),flush=True)
                last_log_step=step; last_log_time=now
        del components,loss,pred,labels,valid,batch
        if step%args.save_every==0 or step==limit:
            save(run,model,optim,step,config,rank)
            if rank==0: print(f"Committed checkpoint {step}",flush=True)
    if limit==args.steps:
        export(run,model,config,rank)
    if rank==0:
        write_json(run/"status.json",dict(state="complete" if limit==args.steps else "checkpointed",step=limit,
                                          resumed_step=start,target=args.steps,utc=utc()))
    barrier()
    if world>1: dist.destroy_process_group()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["frozen","lora","full"],required=True)
    p.add_argument("--lora-branch", choices=LORA_BRANCHES, default="all")
    p.add_argument("--data",type=Path,default=ROOT/"datasets/grasp_pp_lgd_501904d")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=30000)
    p.add_argument("--batch",type=int,default=48)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--save-every",type=int,default=500)
    p.add_argument("--stop-after",type=int,default=None)
    train(p.parse_args())
