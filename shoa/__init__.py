"""SHOA v1.15 reference implementation. The selection policy uses NumPy only."""

from . import policy

__all__ = ["ARMS", "Adapter", "group_cls", "synthetic_inputs", "policy"]


def __getattr__(name):
    # Permit offline analysis of saved outputs on hosts without PyTorch.
    if name in __all__ and name != "policy":
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
