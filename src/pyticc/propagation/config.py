from dataclasses import dataclass
from typing import Literal

import numpy as np
from loguru import logger

from pyticc.propagation.device import normalize_device_spec

Boundary = Literal["adiabatic", "capture"]


# ----------------------------------------------------------------------------------------
def _validate_print_verbose(value: object) -> None:
    """Require the propagation-progress switch to be boolean."""
    if not isinstance(value, bool):
        message = f"Propagation print_verbose must be a boolean, but got {value!r}"
        logger.error(message)
        raise ValueError(message)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Propagation:
    """Radial propagation runtime settings.

    Members:
        boundary: Boundary - local eigenchannel reflection (default),
            or incoming waves in locally open channels. Delves uses a hard wall for reflection.
        memory_mb: float - target transient-memory limit in MiB
        device: str - auto, CPU, or GPU propagation-device request
        print_verbose: bool - whether to emit INFO-level propagation progress
    """

    boundary: Boundary = "adiabatic"
    memory_mb: float = 512.0
    device: str = "auto"
    print_verbose: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "device", normalize_device_spec(self.device))

        if self.boundary not in ("adiabatic", "capture"):
            raise ValueError(f"Propagation boundary must be 'adiabatic' or 'capture', got {self.boundary!r}")
        if not np.isfinite(self.memory_mb) or self.memory_mb <= 0.0:
            message = f"Propagation memory_mb must be positive, but got {self.memory_mb}"
            logger.error(message)
            raise ValueError(message)
        _validate_print_verbose(self.print_verbose)


# ----------------------------------------------------------------------------------------
