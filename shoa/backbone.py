"""Cache the last two CLS attention rows of frozen RoBERTa-base."""

import torch
from torch.nn import functional as F

from .model import group_cls


@torch.no_grad()
def encode(weights, ids, segment, role, observations):
    """Return the eight tensors for Adapter.forward.

    Pass the same RoBERTa-base state dictionary to encode and Adapter.
    Use the same device for all tensors. The "roberta." prefix is optional.

    Both ids and segment have shape [B, T]. Token IDs start with 0 and
    use 1 for padding. Group 0 is the background. Each span from 1 to 4
    must contain a valid token. The role and observations tensors each
    contain floating-point features of shape [B, 4, 16].
    """
    if ids.ndim != 2 or ids.shape != segment.shape or not (ids[:, 0] == 0).all():
        raise ValueError("Expected token and segment matrices with start token 0")
    if role.shape != (ids.shape[0], 4, 16) or observations.shape != role.shape:
        raise ValueError("Expected two [B, 4, 16] descriptor tensors")
    if not ((segment >= 0) & (segment <= 4)).all() or segment.is_floating_point():
        raise ValueError("Segments must be integers 0..4")
    prefix = "roberta." if "roberta.embeddings.word_embeddings.weight" in weights else ""

    def w(name):
        return weights[prefix + name]

    def linear(x, name):
        return F.linear(x, w(name + ".weight"), w(name + ".bias"))

    def norm(x, name):
        return F.layer_norm(x, (768,), w(name + ".weight"), w(name + ".bias"), 1e-5)

    def heads(tensor):
        return tensor.reshape(ids.shape[0], -1, 12, 64).transpose(1, 2)

    valid = ids.ne(1)
    pos = valid.long().cumsum(1) * valid + 1
    h = (F.embedding(ids, w("embeddings.word_embeddings.weight"))
         + F.embedding(pos, w("embeddings.position_embeddings.weight"))
         + w("embeddings.token_type_embeddings.weight")[0])
    h = norm(h, "embeddings.LayerNorm")
    for layer in range(12):
        base = f"encoder.layer.{layer}."
        att = base + "attention."
        query = heads(linear(h if layer < 11 else h[:, :1], att + "self.query"))
        key = heads(linear(h, att + "self.key"))
        value = heads(linear(h, att + "self.value"))
        scores = ((query @ key.transpose(-2, -1)) / 8).masked_fill(
            ~valid[:, None, None, :], -10000.0
        )
        if layer == 10:
            early = group_cls(scores[:, :, 0], value, segment, valid)
        if layer == 11:
            final = group_cls(scores[:, :, 0], value, segment, valid)
            break
        context = (scores.softmax(-1) @ value).transpose(1, 2).reshape_as(h)
        h = norm(h + linear(context, att + "output.dense"), att + "output.LayerNorm")
        inter = F.gelu(linear(h, base + "intermediate.dense"))
        h = norm(h + linear(inter, base + "output.dense"), base + "output.LayerNorm")

    slots = torch.arange(1, 5, device=ids.device)[None, :, None]
    groups = (segment[:, None] == slots) & valid[:, None]
    pooled = ((groups.float() @ h.float()) / groups.sum(-1, keepdim=True)).half()
    return (h[:, 0].contiguous(), pooled, *final, role.float(), observations.float(), *early)
