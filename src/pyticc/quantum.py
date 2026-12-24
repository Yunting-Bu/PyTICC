"""Conversion at the boundary between physical angular momenta and Wigner algebra."""

from collections.abc import Sequence
from math import isfinite
from numbers import Real


def doubled(value: float, name: str, *, signed: bool = False, integer: bool = False) -> int:
    """Validate a physical quantum number before doubling it.

    Inputs:
        value: integer or half-integer angular momentum in units of hbar
        name: parameter name used in diagnostics
        signed: permit negative projections
        integer: require an integral quantum number

    Returns:
        Exact integer representation used by the angular momentum kernels.
    """
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or (not signed and value < 0):
        raise ValueError(f"Invalid {name} quantum number {value!r}")
    twice = 2 * value
    if not isfinite(twice) or twice != int(twice) or (integer and int(twice) % 2):
        expected = "an integer" if integer else "an integer or half-integer"
        raise ValueError(f"{name} must be {expected}, got {value!r}")
    return int(twice)


def doubled_values(values: Sequence[float] | None, name: str) -> tuple[int, ...] | None:
    """Convert a nonempty physical angular momentum selection, preserving its order."""
    if values is None:
        return None
    result = tuple(doubled(value, name) for value in values)
    if not result or len(set(result)) != len(result):
        raise ValueError(f"{name} must contain distinct angular momenta")
    return result
