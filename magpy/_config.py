"""Default device for every tensor magpy creates (DESIGN §1, "Device").

Factories and constants create tensors on `get_device()`. Binary operator ops and `evolve` move
their operands there with `.to` (differentiable, no-op when already there). Coeff constants are
moved to the device of the time tensor when evaluated.
"""

import torch

_device = torch.device("cpu")


def set_default_device(device: str | torch.device) -> None:
    """Set the device used for new magpy tensors and for operands moved by binary ops and evolve."""
    global _device
    _device = torch.device(device)


def get_device() -> torch.device:
    """Return the current default device (cpu until `set_default_device` is called)."""
    return _device
