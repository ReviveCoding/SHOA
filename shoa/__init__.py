"""SHOA attention adapter and NumPy selection policy."""

from . import policy

__all__ = ["ARMS", "Adapter", "group_cls", "synthetic_inputs", "policy"]


def __getattr__(name):
    # Import PyTorch only when the caller needs the model.
    if name in __all__ and name != "policy":
        from . import model

        return getattr(model, name)
    raise AttributeError(name)
