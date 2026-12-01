"""Atomic restart checkpoints for a fixed world size and LG-GraspNet configuration."""
import json
from pathlib import Path
import re
import shutil
import tempfile

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .runtime import ARCH


def barrier():
    if dist.is_initialized():
        dist.barrier(device_ids=[torch.cuda.current_device()])


def write_json(path, document):
    temp = path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(document, indent=2, allow_nan=False))
    temp.replace(path)


def unwrapped(model):
    return model.module if isinstance(model, DDP) else model


def parameters(model):
    return {k:p for k,p in unwrapped(model).named_parameters() if p.requires_grad}


def latest(run):
    pointer=run/"latest.json"
    if not pointer.exists():
        return None
    step=json.loads(pointer.read_text())["step"]
    return run/"checkpoints"/f"step_{step:06d}"


def save(run, model, optim, step, config, rank):
    folder=run/"checkpoints"
    folder.mkdir(exist_ok=True)
    staging=[tempfile.mkdtemp(prefix=".writing_",dir=folder) if rank==0 else None]
    if dist.is_initialized():
        dist.broadcast_object_list(staging,src=0)
    stage=Path(staging[0])
    sharded=config["mode"]=="full"
    if sharded or rank==0:
        # FULL_SHARD exposes the FP32 local pieces after the optimizer step.
        # Store zero-length local pieces too so a restore can verify the layout.
        weights={k:p.detach().to(device="cpu",copy=True) for k,p in parameters(model).items()}
        torch.save({"weights":weights,"optimizer":optim.state_dict()},stage/f"state_{rank}.pt")
        del weights
    torch.save({"cpu":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state()},stage/f"rng_{rank}.pt")
    barrier()
    if rank==0:
        write_json(stage/"metadata.json",{"step":step,"config":config,"format":"fixed-world-fp32-v1"})
        final=folder/f"step_{step:06d}"
        if final.exists():
            # A committed directory may survive a failure before latest.json moved.
            previous=json.loads((final/"metadata.json").read_text())
            if previous!={"step":step,"config":config,"format":"fixed-world-fp32-v1"}:
                raise ValueError("Conflicting checkpoint directory")
            shutil.rmtree(stage)
        else:
            stage.rename(final)
        write_json(run/"latest.json",{"step":step})
        committed=sorted(d for d in folder.iterdir() if d.is_dir() and re.fullmatch(r"step_\d{6}",d.name))
        for old in committed[:-2]:
            if old.resolve().parent==folder.resolve() and (old/"metadata.json").is_file():
                shutil.rmtree(old)
    barrier()


def restore(run, model, optim, config, rank, device):
    directory=latest(run)
    if directory is None:
        return 0
    metadata=json.loads((directory/"metadata.json").read_text())
    if metadata["config"]!=config:
        raise ValueError("Checkpoint configuration differs from requested training run")
    idx=rank if config["mode"]=="full" else 0
    payload=torch.load(directory/f"state_{idx}.pt",map_location="cpu",weights_only=True)
    params=parameters(model)
    if params.keys()!=payload["weights"].keys():
        raise ValueError("Parameter names differ from checkpoint")
    with torch.no_grad():
        for name,p in params.items():
            saved=payload["weights"].pop(name)
            if p.shape!=saved.shape or p.dtype!=saved.dtype:
                raise ValueError(f"Incompatible shard for {name}")
            p.copy_(saved)
    optim.load_state_dict(payload["optimizer"])
    if not optim.state or max(int(v["step"].item()) for v in optim.state.values() if "step" in v)!=metadata["step"]:
        raise ValueError("Optimizer step did not restore")
    rng=torch.load(directory/f"rng_{rank}.pt",map_location="cpu",weights_only=True)
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"],device=device)
    barrier()
    return metadata["step"]


def export(run, model, config, rank):
    mode=config["mode"]
    if mode=="full":
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
        weights=get_model_state_dict(model,options=StateDictOptions(full_state_dict=True,cpu_offload=True))
        if rank==0:
            weights["encoders.clip.logit_scale"]=weights["encoders.clip.logit_scale"].reshape(())
            payload={"model":weights,"mode":mode,"activation_checkpoint":True}
    elif rank==0 and mode=="lora":
        payload={"trainable_state":{k.replace("._checkpoint_wrapped_module.","."):p.detach().cpu()
                                    for k,p in parameters(model).items()},"mode":mode,"activation_checkpoint":True}
    elif rank==0:
        payload={"decoder":{k:t.detach().cpu() for k,t in model.decoder.state_dict().items()},"mode":mode}
    if rank==0:
        payload.update(architecture=ARCH,step=config["steps"],config=config)
        temp=run/"final.pt.tmp"
        torch.save(payload,temp)
        temp.replace(run/"final.pt")
    barrier()
