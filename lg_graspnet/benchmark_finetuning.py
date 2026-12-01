"""Measure real, non-accumulated fine-tuning updates with torchrun."""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .data import GraspAnythingPP
from .finetuning import FineTunedGraspNet, distribute_blocks
from .objective import grasp_loss
from .runtime import ROOT, forward_batch


def samples_of_parameters(model, mode):
    snapshots = {}
    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None or p.numel()==0:
            continue
        if "encoders.clip.visual.transformer." in name:
            group = "clip_visual"
        elif "encoders.clip.transformer." in name:
            group = "clip_text"
        elif "encoders.dino.layer." in name:
            group = "dino"
        elif "decoder.quality." in name:
            group = "decoder"
        else:
            continue
        if group!="decoder" and mode=="lora" and ".up.weight" not in name:
            continue
        if group not in snapshots:
            sample = p.detach().reshape(-1)[:512]
            snapshots[group] = (sample,sample.clone())
    return snapshots


def run(a, log):
    rank = int(os.environ.get("RANK",0))
    world = int(os.environ.get("WORLD_SIZE",1))
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK",0)))
    torch.cuda.set_device(dev)
    log.update(rank=rank, world=world, mode=a.mode, parallel=a.parallel, checkpoint=a.checkpoint,
               planned_steps=a.steps, steps=[], device=torch.cuda.get_device_name(dev),
               baseline_free_mib=round(torch.cuda.mem_get_info(dev)[0]/2**20,1))
    if world>1:
        dist.init_process_group("nccl",device_id=dev,timeout=timedelta(seconds=240))
    if a.batch%world:
        raise ValueError("The global batch must divide evenly across ranks")
    local=a.batch//world
    log.update(global_batch=a.batch, local_batch=local, lora_rank=8 if a.mode=="lora" else None)
    torch.manual_seed(42)
    data=GraspAnythingPP(a.manifest)
    sampler=DistributedSampler(data,num_replicas=world,rank=rank,shuffle=True,seed=42,drop_last=True)
    loader=DataLoader(data,batch_size=local,sampler=sampler,drop_last=True,num_workers=0)
    model=FineTunedGraspNet(ROOT/"checkpoints",a.mode)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.update(trainable_params=trainable, all_params=sum(p.numel() for p in model.parameters()))
    shard=a.parallel=="fsdp"
    if shard and world==1: raise ValueError("Use one process without sharding")
    log["stage"]="model_placement"
    model=distribute_blocks(model,dev,a.checkpoint,shard)
    if world>1 and not shard:
        model=DDP(model,device_ids=[dev.index],gradient_as_bucket_view=True,
                  broadcast_buffers=False,find_unused_parameters=a.mode=="full")
    model.train()
    optim=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-4,
                            weight_decay=1e-4,fused=True)
    torch.cuda.reset_peak_memory_stats(dev)
    iterator=iter(loader)
    epoch=0
    for step in range(1,a.steps+1):
        log["current_step"]=step
        try:
            batch=next(iterator)
        except StopIteration:
            epoch+=1
            sampler.set_epoch(epoch)
            iterator=iter(loader)
            batch=next(iterator)
        gathered=[None]*world
        if world>1:
            dist.all_gather_object(gathered,batch["key"])
        else:
            gathered[0]=batch["key"]
        if len({key for group in gathered for key in group})!=a.batch:
            raise RuntimeError("Global batch does not contain the requested number of unique samples")
        optim.zero_grad(set_to_none=True)
        log["stage"]="forward"
        output=forward_batch(model,batch,dev,True)
        labels=batch["target"].to(dev)
        valid=batch["valid"].to(dev)
        losses=grasp_loss(output, labels, valid)
        local_count=(labels[:,:1].bool() & valid).sum().float()
        count=local_count.clone()
        if world>1: dist.all_reduce(count)
        loss=losses["total"]*(world*local_count/count)
        log["stage"]="backward"
        loss.backward()
        log["stage"]="optimizer"
        norm=(model.clip_grad_norm_(1.) if shard else
              torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
        watched=samples_of_parameters(model,a.mode)
        optim.step()
        delta=torch.zeros(4,device=dev)
        groups=("clip_visual","clip_text","dino","decoder")
        for i,g in enumerate(groups):
            if g in watched:
                now,before=watched[g]
                delta[i]=(now-before).abs().max()
        if world>1:
            dist.all_reduce(delta,op=dist.ReduceOp.MAX)
        meanloss=loss.detach()
        if world>1:
            dist.all_reduce(meanloss)
            meanloss/=world
        torch.cuda.synchronize()
        rec={"step":step,"loss":meanloss.item(),"grad_norm":float(norm),
             "parameter_change":dict(zip(groups,delta.tolist()))}
        if min(rec["parameter_change"].values())<=0 or not all(math.isfinite(v) for v in
                [rec["loss"],rec["grad_norm"],*rec["parameter_change"].values()]):
            raise RuntimeError(f"Non-finite or missing update: {rec}")
        log["steps"].append(rec)
        if rank==0: print(json.dumps(rec),flush=True)
        del output,loss,losses,labels,valid,watched
    log.update(status="pass",stage="done")
    if world>1: dist.destroy_process_group()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["lora","full"],required=True)
    p.add_argument("--parallel",choices=["ddp","fsdp"],default="ddp")
    p.add_argument("--checkpoint",action="store_true")
    p.add_argument("--batch",type=int,default=48)
    p.add_argument("--steps",type=int,default=5)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rank=int(os.environ.get("RANK",0))
    t=time.monotonic()
    log={"status":"starting","rank":rank,"torch":str(torch.__version__)}
    failed=False
    try:
        run(a,log)
    except BaseException as err:
        log.update(status="oom" if isinstance(err,torch.OutOfMemoryError) or "out of memory" in str(err).lower() else "error",
                   error=str(err),traceback=traceback.format_exc())
        print(log["traceback"],file=sys.stderr,flush=True)
        failed=True
    finally:
        log["elapsed_seconds"]=round(time.monotonic()-t,2)
        if torch.cuda.is_initialized():
            log["peak_allocated_mib"]=round(torch.cuda.max_memory_allocated()/2**20,1)
            log["peak_reserved_mib"]=round(torch.cuda.max_memory_reserved()/2**20,1)
        (a.out/f"rank_{rank}.json").write_text(json.dumps(log,indent=2))
    if failed:
        os._exit(2)
