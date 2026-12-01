"""Frozen CLIP and DINOv3 encoders with a language-conditioned dense grasp decoder."""
import math
from pathlib import Path

import clip
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel


class FrozenEncoders(nn.Module):
    def __init__(self, checkpoints, dino_dtype):
        super().__init__()
        root = Path(checkpoints)
        self.clip, _ = clip.load(str(root / "openai-clip-vit-large-patch14-336/ViT-L-14-336px.pt"),
                                 jit=False, device="cpu")
        self.dino = AutoModel.from_pretrained(root / "dinov3-vith16plus", local_files_only=True,
                                              dtype=dino_dtype)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, clip_rgb, dino_rgb, tokens):
        return self.encode(clip_rgb, dino_rgb, tokens)

    def dino_features(self, rgb):
        states = self.dino(pixel_values=rgb.to(self.dino.dtype), output_hidden_states=True)
        return [states.hidden_states[i] for i in (8, 16, 24, 32)]

    def encode(self, clip_rgb, dino_rgb, tokens):
        vision = self.clip.visual
        patch = vision.conv1(clip_rgb).flatten(2).transpose(1, 2)
        cls = vision.class_embedding.to(patch).expand(len(patch), 1, -1)
        seq = torch.cat([cls, patch], dim=1) + vision.positional_embedding.to(patch)
        seq = vision.transformer(vision.ln_pre(seq).transpose(0, 1)).transpose(0, 1)
        patch = seq[:, 1:]
        aligned = vision.ln_post(patch) @ vision.proj

        text = self.clip.token_embedding(tokens) + self.clip.positional_embedding
        text = self.clip.transformer(text.transpose(0, 1)).transpose(0, 1)
        text = self.clip.ln_final(text)
        eos = tokens.argmax(dim=1)
        sentence = text[torch.arange(len(text), device=text.device), eos] @ self.clip.text_projection
        pad = torch.arange(tokens.size(1), device=tokens.device)[None, :] > eos[:, None]
        prior = (F.normalize(aligned.float(), dim=-1) *
                 F.normalize(sentence.float(), dim=-1)[:, None]).sum(-1)

        start = 1 + self.dino.config.num_register_tokens
        def grid(x):
            return x.transpose(1, 2).reshape(x.size(0), x.size(2), 24, 24).float()
        layers = [grid(state[:, start:]) for state in self.dino_features(dino_rgb)]
        return layers, grid(patch), prior.reshape(-1, 1, 24, 24), text.float(), sentence.float(), pad


class Projection(nn.Module):
    """Per-patch channel projection and LayerNorm."""
    def __init__(self, incoming, width=256):
        super().__init__()
        self.conv = nn.Conv2d(incoming, width, 1)
        self.norm = nn.LayerNorm(width)

    def forward(self, x):
        x = self.conv(x).permute(0, 2, 3, 1)
        return self.norm(x).permute(0, 3, 1, 2).contiguous()


def position_encoding(size=24, width=256):
    axis = torch.arange(size, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    frequencies = 10000 ** (-torch.arange(width // 4) / (width // 4))
    x, y = x.flatten()[:, None] * frequencies, y.flatten()[:, None] * frequencies
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=1)[None]


def conv_block(incoming, outgoing):
    return nn.Sequential(nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
                         nn.GroupNorm(8, outgoing), nn.GELU())


class ResidualConv(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(conv_block(width, width),
                                   nn.Conv2d(width, width, 3, padding=1, bias=False),
                                   nn.GroupNorm(8, width))

    def forward(self, x):
        return F.gelu(x + self.block(x))


class LanguageSkip(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.project = Projection(1280)
        self.resize = nn.Identity() if factor == 1 else nn.ConvTranspose2d(256, 256, factor, stride=factor)
        self.modulate = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 512))
        nn.init.zeros_(self.modulate[-1].weight)
        nn.init.zeros_(self.modulate[-1].bias)
        self.refine = ResidualConv(256)

    def forward(self, deep, shallow, sentence):
        skip = self.resize(self.project(shallow))
        gamma, beta = self.modulate(sentence).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        if deep.shape[-2:] != skip.shape[-2:]:
            deep = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(deep + (1 + gamma) * skip + beta)


class GraspDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.dino_project = Projection(1280)
        self.clip_project = Projection(1024)
        self.gate = nn.Conv2d(513, 256, 1)
        self.prior_project = nn.Conv2d(1, 256, 1)
        self.text_project = nn.Linear(768, 256)
        self.register_buffer("position", position_encoding(), persistent=False)
        self.attention = nn.ModuleList([
            nn.TransformerDecoderLayer(256, 8, dim_feedforward=1024, norm_first=True,
                                       activation="gelu", dropout=0.0, batch_first=True)
            for _ in range(2)
        ])
        self.skips = nn.ModuleList(LanguageSkip(factor) for factor in (1, 2, 4))
        self.upsample = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                      conv_block(256, 128),
                                      nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                      conv_block(128, 64))
        self.quality = nn.Conv2d(64, 1, 1)
        self.angle = nn.Conv2d(64, 2, 1)
        self.width = nn.Conv2d(64, 1, 1)
        self.height = nn.Conv2d(64, 1, 1)
        nn.init.constant_(self.quality.bias, math.log(0.01 / 0.99))

    def forward(self, layers, visual, prior, text, sentence, padding):
        geom = self.dino_project(layers[-1])
        semantic = self.clip_project(visual)
        gate = self.gate(torch.cat([geom, semantic, prior.to(geom)], dim=1)).sigmoid()
        fused = gate * geom + (1 - gate) * semantic + self.prior_project(prior)
        seq = fused.flatten(2).transpose(1, 2) + self.position.to(fused)
        words = self.text_project(text)
        for layer in self.attention:
            seq = layer(seq, words, memory_key_padding_mask=padding)
        decoded = seq.transpose(1, 2).reshape_as(fused)
        for block, shallow in zip(self.skips, reversed(layers[:-1])):
            decoded = block(decoded, shallow, sentence)
        dense = self.upsample(decoded)
        return {"quality_logits": self.quality(dense).float(), "angle": self.angle(dense).float().tanh(),
                "width": self.width(dense).float().sigmoid(), "height": self.height(dense).float().sigmoid()}


class LGGraspNet(nn.Module):
    def __init__(self, checkpoints, dino_dtype=torch.float32):
        super().__init__()
        self.encoders = FrozenEncoders(checkpoints, dino_dtype)
        self.decoder = GraspDecoder()

    def forward(self, clip_rgb, dino_rgb, tokens):
        return self.decoder(*self.encoders(clip_rgb, dino_rgb, tokens))
