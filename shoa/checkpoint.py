"""Read the original width-16 adapters directly from the v1.15.2 ZIPs."""

import argparse
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from . import policy
from .model import Adapter, ARMS, TASKS


SEEDS = (15013, 15031, 15053, 15073, 15091, 15107)
CLASSES = {t: 2 for t in TASKS}
CLASSES.update(nli=3, event=3, contract=3, rams=65)
PROTOCOL = "a928d64dcf66fc4dd660f5e3db3e7953d9b97b7e2cdd790ea09ed78fc5317c7b"
BACKBONE = {
    "model.safetensors": "5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81",
    "tokenizer.json": "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
}
# Pin the two member lists separately so loading one fit takes only two small reads.
_INDEX = {
    "0da3595427c6b87a0550d49c3e71eb6f7f906554c524f3804b0721385f59b10c": ARMS[:1],
    "d06b29592cc3a4759b00f410d6f07aab5b04cba9e22644c034e3ef28c09302bc": ARMS[1:],
}
_METADATA = {"policy", "threshold", "risk", "order", "protocol"}


def backbone(directory, device="cpu"):
    """Verify and load the two original RoBERTa files, without network access."""
    from safetensors import safe_open
    from tokenizers import Tokenizer

    root = Path(directory)
    for name, expected in BACKBONE.items():
        digest = hashlib.sha256()
        with (root / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}")
    with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as f:
        weights = {
            k: f.get_tensor(k).to(device=device, dtype=torch.float16)
            for k in f.keys() if k.startswith("roberta.")
        }
    return weights, Tokenizer.from_file(str(root / "tokenizer.json"))


def _read(archive, name, limit=1024 * 1024):
    if archive.getinfo(name).file_size > limit:
        raise ValueError(f"Unexpected size for {name}")
    return archive.read(name)


def _index(archive):
    data = _read(archive, "SHA256SUMS", 100000)
    arms = _INDEX.get(hashlib.sha256(data).hexdigest())
    if arms is None:
        raise ValueError("Unrecognized checkpoint index")
    items = {name: sha for sha, name in (line.split() for line in data.decode("ascii").splitlines())}
    expected = {f"{t}_{s}_{a}.npz" for t in TASKS for s in SEEDS for a in arms}
    members = archive.namelist()
    if (set(items) != expected or len(members) != len(expected) + 2
            or set(members) != expected | {"SOURCES.md", "SHA256SUMS"}):
        raise ValueError("Archive contents do not match the study grid")
    return items


def _checked(archive, index, name):
    if name not in index:
        raise ValueError(f"{name} is absent. Check the task, seed and archive.")
    raw = _read(archive, name)
    if hashlib.sha256(raw).hexdigest() != index[name]:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return raw


def verify(path):
    """Check the study grid and every original NPZ digest."""
    with ZipFile(path) as archive:
        index = _index(archive)
        for name in index:
            _checked(archive, index, name)
        return len(index)


@dataclass
class Fit:
    model: Adapter
    rule: np.ndarray
    threshold: float

    @torch.no_grad()
    def predict(self, inputs):
        """Return class IDs, fused logits and path weights for a batch."""
        packed = self.model.outputs(inputs).cpu().numpy()
        logits, mix = policy.route(*policy.unpack(packed, self.model.C), self.rule)
        return policy.classify(logits, self.threshold), logits, mix


def _restore(raw, weights, task, arm):
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        if str(data["protocol"]) != PROTOCOL:
            raise ValueError("Unexpected training protocol")
        rule = data["policy"]
        threshold = float(data["threshold"])
        if not np.isfinite(threshold) or not any(
            np.array_equal(rule, np.asarray(r, np.float32)) for r in policy.GRID
        ):
            raise ValueError("Invalid development rule")
        # Loading a trained fit should not advance the caller's initialization seed.
        with torch.random.fork_rng(devices=[]):
            model = Adapter(weights, CLASSES[task], prior=data["prior"], old=data["old"],
                            arm=arm, task=task, width=16)
        state = model.state_dict()
        if set(data.files) != set(state) | _METADATA:
            raise ValueError("Unexpected checkpoint fields")
        tensors = {}
        for key, field in state.items():
            value = torch.from_numpy(data[key])
            if (value.shape != field.shape or value.dtype != field.dtype
                    or not torch.isfinite(value).all()):
                raise ValueError(f"Invalid tensor {key}")
            if key in {"mode", "flags", "maps", "neutral"} and not torch.equal(value, field):
                raise ValueError(f"Operator or task mismatch in {key}")
            tensors[key] = value
        model.load_state_dict(tensors, strict=True)
    return Fit(model.to(model.frozen_output_dense_weight.device).eval(), rule, threshold)


def load_checkpoint(path, weights, *, task="nli", seed=15013, arm="SHOA"):
    """Load one verified fit and its development policy. Keep the ZIP intact."""
    if task not in TASKS or arm not in ARMS or seed not in SEEDS:
        raise ValueError("Unknown task, operator or seed")
    with ZipFile(path) as archive:
        raw = _checked(archive, _index(archive), f"{task}_{seed}_{arm}.npz")
    return _restore(raw, weights, task, arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify all fits in one or both archives.")
    parser.add_argument("archives", nargs="+", type=Path)
    for path in parser.parse_args().archives:
        print(f"{path.name}   {verify(path)} checkpoints verified")
