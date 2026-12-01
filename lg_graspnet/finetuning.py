"""Adapters, trainable feature extraction and block-level memory policies for LG-GraspNet."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from clip.model import LayerNorm as ClipLayerNorm
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy

from .model import FrozenEncoders, GraspDecoder


LORA_BRANCHES = ("all", "clip_visual", "clip_text", "dino")


class LowRank(nn.Module):
    def __init__(self, width, rank, alpha):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.up(self.down(x)) * self.scale


class AdaptedLinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.adapter = LowRank(base.in_features, rank, alpha)

    def forward(self, x):
        return self.base(x) + self.adapter(x)


class ClipQVAttention(nn.Module):
    """OpenAI CLIP's packed self-attention, with activation-space Q and V adapters."""
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.query_adapter = LowRank(base.embed_dim, rank, alpha)
        self.value_adapter = LowRank(base.embed_dim, rank, alpha)

    def forward(self, query, key, value, need_weights=False, attn_mask=None):
        if need_weights or query is not key or key is not value:
            raise ValueError("Expected CLIP self-attention")
        length, batch, width = query.shape
        heads = self.base.num_heads
        q, k, v = F.linear(query, self.base.in_proj_weight, self.base.in_proj_bias).chunk(3, dim=-1)
        q = q + self.query_adapter(query)
        v = v + self.value_adapter(query)
        def split(t):
            return t.reshape(length, batch, heads, width//heads).permute(1, 2, 0, 3)
        # The original CLIP text mask is upper triangular. Its visual tower has no mask.
        out = F.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=attn_mask is not None)
        out = out.permute(2, 0, 1, 3).reshape(length, batch, width)
        return self.base.out_proj(out), None


class TrainableEncoders(FrozenEncoders):
    def train(self, mode=True):
        return nn.Module.train(self, mode)

    def forward(self, clip_rgb, dino_rgb, tokens):
        return self.encode(clip_rgb, dino_rgb, tokens)

    def dino_features(self, rgb):
        # Capture only the four task outputs, including when blocks are wrapped by FSDP.
        dino = self.dino
        pixels = rgb.to(dino.embeddings.patch_embeddings.weight.dtype)
        x = dino.embeddings(pixels)
        position = dino.rope_embeddings(pixels)
        states = []
        for i, block in enumerate(dino.layer, 1):
            x = block(x, position_embeddings=position)
            if i in (8, 16, 24, 32):
                states.append(x)
        return states


class FineTunedGraspNet(nn.Module):
    def __init__(self, checkpoints, mode, rank=8, alpha=16, lora_branch="all"):
        super().__init__()
        if mode not in {"full","lora"}:
            raise ValueError(mode)
        if lora_branch not in LORA_BRANCHES or (mode != "lora" and lora_branch != "all"):
            raise ValueError(f"Invalid LoRA branch for {mode}: {lora_branch}")
        self.encoders = TrainableEncoders(checkpoints, torch.float32 if mode=="full" else torch.bfloat16)
        self.decoder = GraspDecoder()
        if mode=="full":
            self.encoders.requires_grad_(True)
        else:
            # Keep initialization order identical to the all-branch control, even
            # when only one branch's adapters are attached to the live model.
            for name, seq in zip(("clip_visual", "clip_text"), self.clip_blocks):
                for block in seq:
                    adapted = ClipQVAttention(block.attn, rank, alpha)
                    if lora_branch in ("all", name):
                        block.attn = adapted
            for block in self.encoders.dino.layer:
                attn = block.attention
                query = AdaptedLinear(attn.q_proj, rank, alpha)
                value = AdaptedLinear(attn.v_proj, rank, alpha)
                if lora_branch in ("all", "dino"):
                    attn.q_proj, attn.v_proj = query, value

    @property
    def clip_blocks(self):
        c = self.encoders.clip
        return c.visual.transformer.resblocks, c.transformer.resblocks

    def forward(self, clip_rgb, dino_rgb, tokens):
        return self.decoder(*self.encoders(clip_rgb, dino_rgb, tokens))


class PrecisionSafeClipNorm(ClipLayerNorm):
    def forward(self, x):
        return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(),
                            self.bias.float(), self.eps).to(x.dtype)


def distribute_blocks(model, device, activation_checkpoint, shard):
    if shard:
        # The contrastive temperature is unused by the grasp objective. FSDP1
        # requires every managed parameter to have at least one dimension.
        clip = model.encoders.clip
        clip.logit_scale = nn.Parameter(clip.logit_scale.detach().reshape(1),
                                        requires_grad=clip.logit_scale.requires_grad)
        # OpenAI CLIP evaluates LayerNorm in fp32. FSDP materializes its weights in bf16.
        for module in model.encoders.clip.modules():
            if type(module) is ClipLayerNorm:
                module.__class__ = PrecisionSafeClipNorm
        policy = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                buffer_dtype=torch.float32, cast_forward_inputs=True)
        def wrap(block):
            return FSDP(block, device_id=device, mixed_precision=policy, use_orig_params=True,
                        sharding_strategy=ShardingStrategy.FULL_SHARD, limit_all_gathers=True)
    else:
        def wrap(block):
            return block

    model.to(device)
    for blocks in (*model.clip_blocks, model.encoders.dino.layer):
        for i, block in enumerate(blocks):
            blocks[i] = wrap(checkpoint_wrapper(block) if activation_checkpoint else block)
    if activation_checkpoint:
        decoder = model.decoder
        for blocks in (decoder.attention, decoder.skips):
            for i, block in enumerate(blocks):
                blocks[i] = checkpoint_wrapper(block)
        up = decoder.upsample
        decoder.upsample = nn.Sequential(checkpoint_wrapper(nn.Sequential(up[0], up[1])),
                                         checkpoint_wrapper(nn.Sequential(up[2], up[3])))
    return wrap(model)
