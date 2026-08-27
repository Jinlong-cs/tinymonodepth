from __future__ import annotations

import types

import torch


def _attention_forward(self, x):
    batch, channels, height, width = x.shape
    tokens = height * width
    qkv = self.qkv(x)
    query, key, value = qkv.view(
        batch, self.num_heads, self.key_dim * 2 + self.head_dim, tokens
    ).split([self.key_dim, self.key_dim, self.head_dim], dim=2)
    attention = (query.transpose(-2, -1) @ key) * self.scale
    attention = attention.permute(0, 3, 1, 2).contiguous()
    maximum = attention.max(dim=1, keepdim=True).values
    attention = torch.exp(attention - maximum)
    attention = attention / attention.sum(dim=1, keepdim=True)
    attention = attention.permute(0, 2, 3, 1).contiguous()
    output = (value @ attention.transpose(-2, -1)).view(batch, channels, height, width)
    output = output + self.pe(value.reshape(batch, channels, height, width))
    return self.proj(output)


def _area_attention_forward(self, x):
    batch, _, height, width = x.shape
    tokens = height * width
    qkv = self.qkv(x).flatten(2).transpose(1, 2)
    if self.area > 1:
        qkv = qkv.reshape(batch * self.area, tokens // self.area, self.all_head_dim * 3)
        batch, tokens, _ = qkv.shape
    query, key, value = (
        qkv.view(batch, tokens, self.num_heads, self.head_dim * 3)
        .permute(0, 2, 3, 1)
        .split([self.head_dim, self.head_dim, self.head_dim], dim=2)
    )
    attention = (query * (self.head_dim**-0.5)).transpose(-2, -1) @ key
    attention = attention.permute(0, 3, 1, 2).contiguous()
    maximum = attention.max(dim=1, keepdim=True).values
    attention = torch.exp(attention - maximum)
    attention = attention / attention.sum(dim=1, keepdim=True)
    attention = attention.permute(0, 2, 3, 1).contiguous()
    output = value @ attention.transpose(-2, -1)
    output = output.permute(0, 3, 1, 2)
    value = value.permute(0, 3, 1, 2)
    if self.area > 1:
        output = output.reshape(batch // self.area, tokens * self.area, self.all_head_dim)
        value = value.reshape(batch // self.area, tokens * self.area, self.all_head_dim)
        batch, tokens, _ = output.shape
    output = output.reshape(batch, height, width, self.all_head_dim).permute(0, 3, 1, 2).contiguous()
    value = value.reshape(batch, height, width, self.all_head_dim).permute(0, 3, 1, 2).contiguous()
    return self.proj(output + self.pe(value))


def patch_model_for_rdk(model: torch.nn.Module) -> None:
    """Replace attention softmax with Horizon-friendly primitive operations."""
    from ultralytics.nn.modules.block import AAttn, Attention

    for child in model.children():
        if isinstance(child, AAttn):
            child.forward = types.MethodType(_area_attention_forward, child)
        elif isinstance(child, Attention):
            child.forward = types.MethodType(_attention_forward, child)
        patch_model_for_rdk(child)
