"""Portable SHOA v1.15 adapter for grouped RoBERTa-base CLS attention.

Pass cached representations of the final two attention sites. The early site
updates the query used by the adapter, while the last site changes both the
attention logits and values. The backbone stays frozen. No model files or
datasets are loaded implicitly.
"""

import torch
from torch import nn
from torch.nn import functional as F

ARMS = (
    "SHOA", "Factor13", "Cross14", "ShiftProduct", "TwoHop", "TwoHopShift",
    "SelfAttention", "DotPair", "PairMLP", "Symmetric", "FixedQuery", "Cubic",
    "NoPacket",
)
TASKS = ("rel", "cross", "scope", "event", "nli", "sci", "contract", "rams", "musique", "support")
_LAST_LAYER = {
    "attention.output.dense": (768, 768),
    "attention.output.LayerNorm": (768,),
    "intermediate.dense": (3072, 768),
    "output.dense": (768, 3072),
    "output.LayerNorm": (768,),
}


def group_cls(scores, values, segment, mask):
    """Group frozen CLS attention by background (0) and four role spans (1..4).

    scores are scaled, pre-softmax CLS scores [B, 12, T]. values are the
    projected values [B, 12, T, 64]. segment and the valid-token mask both
    have shape [B, T]. Each row should contain a token in each group.
    Returns [B, 12, 5] log masses and [B, 12, 5, 64] weighted values.
    """
    groups = torch.arange(5, device=segment.device)[None, :, None]
    parts = (segment[:, None] == groups) & mask[:, None].bool()
    if not parts.any(-1).all():
        raise ValueError("Each example must contain background and all four roles")
    masked = scores.float()[:, :, None].masked_fill(~parts[:, None], -1e20)
    return masked.logsumexp(-1), (masked.softmax(-1) @ values.float()).half()


def synthetic_inputs(batch=2):
    """Random CPU tensors for shape and gradient checks only."""
    return (
        torch.randn(batch, 768).half(),
        torch.randn(batch, 4, 768).half(),
        torch.randn(batch, 12, 5),
        torch.randn(batch, 12, 5, 64).half(),
        torch.randn(batch, 4, 16),
        torch.randn(batch, 4, 16),
        torch.randn(batch, 12, 5),
        torch.randn(batch, 12, 5, 64).half(),
    )


def _maps(arm):
    rows = torch.tensor([
        [0, 1, 2, 3], [0, 1, 3, 2], [2, 3, 0, 1], [2, 3, 1, 0],
        [1, 0, 2, 3], [1, 0, 3, 2], [3, 2, 0, 1], [3, 2, 1, 0],
    ])
    if arm in ("DotPair", "PairMLP"):
        rows = rows[:, [0, 1, 0, 1]]
    if arm == "SelfAttention":
        rows = rows[:, [0, 0, 0, 0]]
    return F.one_hot(rows, 4).reshape(32, 4).float()


def _buffer(weights, name, shape):
    for prefix in ("roberta.encoder.layer.11.", "encoder.layer.11.", ""):
        if prefix + name in weights:
            value = torch.as_tensor(weights[prefix + name]).detach()
            if tuple(value.shape) != shape or not value.is_floating_point():
                raise ValueError(f"Expected floating {name} with shape {shape}")
            return value
    raise KeyError(f"Missing frozen layer tensor {name}")


class Adapter(nn.Module):
    """Three-path adapter with the original build's 13 operator settings.

    last_layer maps RoBERTa-base layer 11 parameter names to tensors, with
    or without the encoder prefix. Supply the frozen role projections prior
    [16, 8] and old [24, 8] explicitly. Keep trainable parameters in FP32.
    Call model.to(device) after construction to move all tensors together.
    State dictionaries omit the frozen backbone, so pass it again on reload.
    """

    def __init__(self, last_layer, C, *, prior, old, arm="SHOA", task="nli", width=16):
        super().__init__()
        if C < 2 or width <= 0:
            raise ValueError("At least two classes and a positive width are required")
        self.C, self.K, self.width = C, 2, width
        for name, shape in _LAST_LAYER.items():
            for part, size in (("weight", shape), ("bias", shape[:1])):
                key = f"{name}.{part}"
                value = _buffer(last_layer, key, size)
                self.register_buffer("frozen_" + key.replace(".", "_"), value, persistent=False)
        for name, arr, shape in (("prior", prior, (16, 8)), ("old", old, (24, 8))):
            value = torch.as_tensor(arr, dtype=torch.float32).detach()
            if tuple(value.shape) != shape:
                raise ValueError(f"Expected {name} with shape {shape}")
            self.register_buffer(name, value)
        self.register_buffer("maps", _maps(arm))
        self.register_buffer("mode", torch.zeros(len(ARMS)))
        self.register_buffer("flags", torch.zeros(5))
        self.register_buffer("fixed", torch.linspace(-1, 1, 32))
        self.register_buffer("neutral", (torch.arange(C) == 1).float())
        self.params(arm, task)

        self.local = nn.Linear(48, 32)
        self.token = nn.Linear(768, 32)
        self.align = nn.Sequential(nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 1))
        self.prebias = nn.Linear(32, 12)
        self.early = nn.Linear(768, 32)
        self.q = nn.Linear(768, 32)
        self.value = nn.Linear(32, 32)
        self.orient = nn.Linear(32, 32)
        self.order = nn.Linear(32, 3)
        self.rank = nn.Linear(32, 1)
        self.reflect = nn.Linear(32, 32)
        self.combine = nn.Linear(32, 32)
        self.interact = nn.Linear(32, 32)
        self.bridge = nn.Linear(32, width)
        self.decode = nn.Linear(width, 32)
        self.channels = nn.Linear(32, 32)
        self.emit = nn.Linear(32, width)
        self.bias = nn.Linear(width, 12)
        self.vchange = nn.Linear(width, 64)
        self.pool = nn.Linear(768, 96)
        self.out = nn.Linear(96, C)
        self.guide = nn.Linear(width, 96)
        self.evidence = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))
        self.gain = nn.Sequential(nn.Linear(3 * width + 6, 48), nn.Tanh(), nn.Linear(48, 4))

    @classmethod
    def synthetic(cls, C=3, task="nli", arm="SHOA", width=16):
        """Create a randomly initialized CPU fixture. It has no learned weights."""
        weights = {}
        for name, shape in _LAST_LAYER.items():
            weight = torch.ones(shape) if len(shape) == 1 else torch.randn(shape) / shape[1] ** 0.5
            weights[name + ".weight"] = weight
            weights[name + ".bias"] = torch.zeros(shape[0])
        return cls(
            weights, C, prior=torch.randn(16, 8), old=torch.randn(24, 8),
            arm=arm, task=task, width=width,
        )

    def params(self, arm, task):
        """Set the operator and task flags without resetting learned parameters."""
        if arm not in ARMS or task not in TASKS:
            raise ValueError(f"Unknown operator or task: {arm}, {task}")
        self.maps.copy_(_maps(arm))
        self.mode.copy_(self.mode.new_tensor([float(arm == a) for a in ARMS]))
        self.flags.copy_(self.flags.new_tensor([float(task == t) for t in TASKS[:5]]))

    def _linear(self, x, name):
        stem = "frozen_" + name.replace(".", "_")
        weight = getattr(self, stem + "_weight")
        return F.linear(x.to(weight.dtype), weight, getattr(self, stem + "_bias").to(weight.dtype))

    def _norm(self, x, name):
        stem = "frozen_" + name.replace(".", "_")
        weight = getattr(self, stem + "_weight")
        return F.layer_norm(
            x.to(weight.dtype), (768,), weight, getattr(self, stem + "_bias").to(weight.dtype), 1e-5
        )

    def message(self, x, roles, h, obs, em, ev):
        """Compute quantized relation packets, evidence, and active candidate counts."""
        par, ct, sc, et, _ = self.flags.unbind()
        (
            joint, _, old14, shiftprod, hop, hshift, _, _, mlp, sym, fix, cube, nop
        ) = self.mode.unbind()
        signal = 1.0 - nop
        mu = x[..., :3].mean(2, keepdim=True)
        ex = torch.cat(
            (mu, mu.square(), torch.tanh(5 * mu), mu.abs(), x[..., 3:5], x[..., 7:9]), 2
        )
        features = torch.cat(
            (x, obs, torch.tanh(x @ self.prior), torch.tanh(torch.cat((x, ex), 2) @ self.old)), 2
        )

        # Query correction from the penultimate block's CLS attention.
        align = self.align(features).squeeze(-1)
        local = self.local(features)
        shift = self.prebias(local.tanh()).transpose(1, 2) + align[:, None]
        att = (em + F.pad(shift.tanh() * signal * 2.0, (1, 0))).softmax(-1)
        early = ((att - em.softmax(-1))[:, :, None] @ ev.float()).reshape(-1, 768)
        qb = self.q(F.layer_norm(h.float(), (768,))) + self.early(early) * 2.0
        q = qb.tanh() * (1 - fix) + self.fixed[None] * fix
        context = self.token(F.layer_norm(roles.float(), (768,)))
        latent = local + context * (0.65 - 0.6 * par - 0.65 * ct - 0.5 * sc - 0.58 * et)
        prob = (align * 2).softmax(1)
        witness = (prob[:, :, None] * latent).sum(1)

        raw = x[..., :10]
        base = torch.cat((raw, raw, raw, raw[..., :2]), 2)
        u = torch.tanh(self.value(latent.tanh()) * 0.64 + latent * 0.36 + par * torch.tanh(5 * mu) * 1.55)
        u = u * (1 - 0.98 * ct) + base * ct
        allr = (self.maps @ u).reshape(-1, 8, 4, 32)
        act = allr[:, :, :3].mean(2)
        prior = (self.maps @ x[..., 3:4]).reshape(-1, 8, 4)
        ranks = (
            (act * q[:, None]).sum(-1) * 0.19
            + prior[:, :, :3].sum(2) * (0.12 + 3 * par - 0.12 * ct)
            + self.rank(allr[:, :, 2]).squeeze(-1)
        )
        # Cross uses an ordered input. Other tasks may tie on role reversals.
        ranks = ranks * (1 - ct) + ct * self.fixed[:8].flip(0)[None, :] * 40
        idx = ranks.topk(self.K, dim=1).indices
        score = ranks.gather(1, idx)
        keep = (score >= score[:, :1] - 1.2).float()
        w = score.softmax(-1) * keep
        w = w / w.sum(1, keepdim=True)
        sel = allr.gather(1, idx[:, :, None, None].expand(-1, -1, 4, 32))
        a, b, c, d = sel.unbind(2)

        def shifted(z, direction):
            r = z[..., :10]
            return torch.cat((r, torch.roll(r, direction, 2), torch.roll(r, -direction, 2), z[..., 30:]), 2)

        aligned = joint + hshift + fix + sym + shiftprod
        b = b + aligned * (shifted(b, 1) - b) * ct
        d = d + aligned * (shifted(d, -1) - d) * ct
        sign = 2 * sym - 1
        g = self.orient(q).tanh()[:, None] * (1 - ct)
        pair = a * b + 0.16 * g * (a + sign * b)

        # Compute both routes on the shared graph, then select by arm.
        msg = self.bridge(pair + (0.3 * (a - b) + 0.3 * self.reflect(a + b)).tanh() * (1 - ct))
        dec = self.decode(msg.half().float())
        two = hop + hshift + mlp
        first = pair * (1 - two) + dec * two
        orient = first * (1 - mlp) + first.tanh() * mlp
        tri = first * c * (1 - cube) + cube * ((a + b + c) / 3).pow(3)
        four = tri * d
        rho = self.order(q + act.mean(1)).softmax(-1)
        mix = rho[:, 0:1, None] * first + rho[:, 1:2, None] * tri + rho[:, 2:3, None] * four
        low = 1.3 * orient + 0.1 * g
        middle = 2.4 * mix * (1 - ct) + ct * 1.3 * four + 0.1 * g

        left = a * (1 - two) + first * two
        right = b * (1 - two) + first * two
        f = self.interact(left * c + right * d + 0.3 * g * (left + sign * right)).tanh()
        k = self.combine(right * c + sign * left * d + 0.5 * (c + sign * d)).tanh()
        bind = (latent.tanh() * prob[:, :, None]).sum(1)[:, None]
        res = f * k
        multi = (self.channels(bind + q[:, None]).tanh() * bind + res) * 0.72
        gated = (
            res * old14
            + (joint + sym + fix) * (multi * (1 - ct) + ct * ((a * c) * (b * d) + 0.16 * res))
            + (hop + hshift) * res * 0.7
        )
        high = middle + gated
        paths = torch.stack((low, middle, high), 1)
        mixpath = (paths * w[:, None, :, None]).sum(2)[:, :, None]
        extra = (0.48 * u + 0.38 * prob[:, :, None] * latent.tanh())[:, None] * (1 - ct)
        packet = self.emit(mixpath + extra).tanh() * signal
        suff = self.evidence(torch.cat((q, witness), 1)).squeeze(1) * signal
        return packet.half().float(), suff, keep.sum(1)

    def forward(self, inputs):
        """Return path logits [B,3,C], utility logits [B,4], evidence and counts.

        In order, inputs are the final layer input CLS [B,768], its four
        pooled role vectors [B,4,768], final group masses and values from
        group_cls, two FP32 descriptor tensors [B,4,16] for role features
        and observations, and penultimate group masses and values.
        """
        h, roles, logs, v, x, obs, em, ev = inputs
        p, suff, kept = self.message(x, roles, h, obs, em, ev)
        shifts = self.bias(p) - self.bias.bias
        boost = F.pad(shifts.tanh().transpose(2, 3) * 2.0, (1, 0))
        att = (logs[:, None] + boost).softmax(-1)
        change = (self.vchange(p) - self.vchange.bias).tanh() * 0.7
        val = (att.transpose(1, 2) @ v.float()).transpose(1, 2)
        val = val + att[:, :, :, 1:] @ change

        r = self._linear(val.reshape(-1, 3, 768).half(), "attention.output.dense")
        z = self._norm(r + h[:, None], "attention.output.LayerNorm")
        inter = F.gelu(self._linear(z, "intermediate.dense"))
        z = self._norm(z + self._linear(inter, "output.dense"), "output.LayerNorm")
        avg = p.mean(2)
        feat = self.pool(F.layer_norm(z.float(), (768,))) + 0.8 * (self.guide(avg) - self.guide.bias)
        logits = self.out(feat.tanh()) + 0.32 * self.flags[4] * suff[:, None, None] * self.neutral
        top = logits.detach().topk(2, dim=-1).values
        conf = top[:, :, 0] - top[:, :, 1]
        meta = torch.cat((avg.detach().flatten(1), conf, obs[:, 0, :2], suff.detach()[:, None]), 1)
        return logits, self.gain(meta), suff, kept

    def objective(self, inputs, y, weight):
        """Weighted three-path training loss and auxiliary terms."""
        z, u, suff, _ = self(inputs)
        ce = F.cross_entropy(
            z.flatten(0, 1), y[:, None].expand(-1, 3).reshape(-1), reduction="none"
        ).reshape(-1, 3)
        ok = z.detach().argmax(-1) == y[:, None]
        gain = (~ok[:, :1] & ok[:, 1:]).float()
        harm = (ok[:, :1] & ~ok[:, 1:]).float()
        target = torch.cat((gain, harm), 1)
        prob = (u * 0.5).tanh() * 0.5 + 0.5
        utility = ((prob - target).square() * (1 + 2 * target)).mean(1)
        ref = ce[:, :1].detach()
        tail = (F.relu(ce[:, 1:] - ref - 0.12) * (ref < 0.5).float()).mean(1)
        ev = ((suff * 0.5).tanh() * 0.5 + 0.5 - (y == 1).float()).square() * self.flags[4]
        loss = ce[:, 0] * 0.42 + ce[:, 1] * 0.66 + ce[:, 2] + 0.20 * tail + 0.55 * utility + 0.25 * ev
        return (weight * loss).sum() / weight.sum().clamp_min(1.0)

    def outputs(self, inputs):
        """Pack the model output into the [B, 3*C+6] array used by policy.unpack."""
        z, u, suff, kept = self(inputs)
        meta = torch.cat((u, suff[:, None], kept[:, None]), 1)
        return torch.cat((z.flatten(1), meta), 1)
