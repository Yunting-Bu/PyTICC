"""Pre-computation filtering for states, energies, external fields, and partial waves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from pyticc.constants import EnergyUnit, FieldUnit, energy_to_au, field_to_au, validate_field_unit

if TYPE_CHECKING:
    from pyticc.postprocess.adapters import NormalizedBlock
    from pyticc.postprocess.schema import StateKey, StateSelector

EnergyScope = Literal["total", "collision"]
IndexSelector = int | slice | Sequence[int]


def _is_structureless_x(states: Sequence[StateKey]) -> bool:
    if not states:
        return False
    first_kind = states[0].kind
    if first_kind == "closed_shell":
        return all(s.get("j_X") == 0 and s.get("v_X") is None and s.get("t_X") is None and s.get("electronic_state_X") is None for s in states)
    if first_kind == "spin":
        return all(s.get("two_f_X") == 0 and s.get("tau_X") == 0 and s.get("parity_X") == 1 and "v_X" not in s.as_dict() for s in states)
    if first_kind in ("electric", "magnetic"):
        x_vals = {(s.get("two_m_X"), s.get("alpha_X"), s.get("parity_X")) for s in states}
        return len(x_vals) == 1
    return False


def _to_doubled_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer or half-integer, got {value!r}")
    scaled = float(value) * 2.0
    rounded = round(scaled)
    if not isfinite(scaled) or abs(scaled - rounded) > 1.0e-9:
        raise ValueError(f"{name} must be an integer or half-integer, got {value!r}")
    return int(rounded)


def _normalize_state_mapping(mapping: Mapping[str, Any], states: Sequence[StateKey]) -> dict[str, Any]:
    if not states:
        return dict(mapping)
    available_keys: set[str] = set()
    for state in states:
        available_keys.update(state.as_dict().keys())
    kind = states[0].kind
    short_to_y = _is_structureless_x(states)

    normalized: dict[str, Any] = {}
    for raw_key, raw_val in mapping.items():
        key = str(raw_key)
        val = raw_val

        # Delves aliases
        if kind == "delves":
            if key == "arrangement":
                key = "a"
            if key not in available_keys:
                raise ValueError(f"Unknown Delves state selector key {raw_key!r}; available keys: {sorted(available_keys)}")
            normalized[key] = val
            continue

        # Short aliases for single-active-monomer systems
        if short_to_y:
            short_map = {
                "v": "v_Y",
                "j": "j_Y" if kind == "closed_shell" else "f_Y",
                "t": "t_Y",
                "state": "electronic_state_Y",
                "electronic_state": "electronic_state_Y",
                "f": "f_Y",
                "two_f": "two_f_Y",
                "tau": "tau_Y",
                "parity": "parity_Y",
                "epsilon": "parity_Y",
                "m": "m_Y",
                "two_m": "two_m_Y",
                "alpha": "alpha_Y",
            }
            if key in short_map:
                key = short_map[key]

        # Standard field aliases
        if key == "state_X":
            key = "electronic_state_X"
        elif key == "state_Y":
            key = "electronic_state_Y"
        elif key == "epsilon_X":
            key = "parity_X"
        elif key == "epsilon_Y":
            key = "parity_Y"
        elif key in ("f_X", "j_X") and kind == "spin":
            key = "two_f_X"
            val = _to_doubled_int(val, raw_key)
        elif key in ("f_Y", "j_Y") and kind == "spin":
            key = "two_f_Y"
            val = _to_doubled_int(val, raw_key)
        elif key == "m_X" and kind in ("electric", "magnetic"):
            key = "two_m_X"
            val = _to_doubled_int(val, raw_key)
        elif key == "m_Y" and kind in ("electric", "magnetic"):
            key = "two_m_Y"
            val = _to_doubled_int(val, raw_key)

        if key not in available_keys:
            raise ValueError(f"Unknown state selector key {raw_key!r}; available keys: {sorted(available_keys)}")
        normalized[key] = val

    return normalized


def _swap_xy_dict(mapping: Mapping[str, Any]) -> dict[str, Any]:
    swapped: dict[str, Any] = {}
    for key, val in mapping.items():
        if key.endswith("_X"):
            swapped[key[:-2] + "_Y"] = val
        elif key.endswith("_Y"):
            swapped[key[:-2] + "_X"] = val
        else:
            swapped[key] = val
    return swapped


def _matches_dict(state: StateKey, target: Mapping[str, Any]) -> bool:
    data = state.as_dict()
    for key, expected in target.items():
        if data.get(key) != expected:
            return False
    return True


def resolve_states(
    states: Sequence[StateKey],
    selector: StateSelector,
    *,
    allow_multiple: bool = False,
    molecule_exchange: int = 0,
    role: str = "state",
) -> tuple[StateKey, ...]:
    """Match a ``StateSelector`` against available asymptotic states."""
    unique_states = tuple(dict.fromkeys(states))
    if not unique_states:
        raise ValueError(f"No asymptotic states are available to select {role}")

    matched: list[StateKey]
    if callable(selector):
        matched = [state for state in unique_states if bool(selector(state))]
    elif isinstance(selector, Mapping):
        normalized = _normalize_state_mapping(selector, unique_states)
        swapped = _swap_xy_dict(normalized) if molecule_exchange else None
        matched = [state for state in unique_states if _matches_dict(state, normalized) or (swapped is not None and _matches_dict(state, swapped))]
    else:
        # StateKey instance
        target_dict = selector.as_dict()
        swapped = _swap_xy_dict(target_dict) if molecule_exchange else None
        matched = [
            state
            for state in unique_states
            if state == selector or (swapped is not None and _matches_dict(state, swapped) and len(state.fields) == len(target_dict))
        ]

    if not matched:
        available = ", ".join(str(state) for state in unique_states[:12])
        suffix = "..." if len(unique_states) > 12 else ""
        raise ValueError(f"No {role} matched {selector!r}; available ({len(unique_states)}): {available}{suffix}")
    if not allow_multiple and len(matched) > 1:
        names = ", ".join(str(state) for state in matched[:8])
        raise ValueError(f"Selector {selector!r} for {role} matched {len(matched)} states ({names}); specify unique quantum numbers")
    return tuple(matched)


def _normalize_index_sequence(indices: IndexSelector, size: int, name: str) -> NDArray[np.int64]:
    if isinstance(indices, bool):
        raise ValueError(f"{name} must not be a bool")
    if isinstance(indices, slice):
        return np.asarray(range(*indices.indices(size)), dtype=np.int64)
    if isinstance(indices, Integral):
        raw = [int(indices)]
    elif isinstance(indices, Sequence | np.ndarray) and not isinstance(indices, str | bytes):
        raw = []
        for item in indices:
            if isinstance(item, bool) or not isinstance(item, Integral):
                raise ValueError(f"{name} entries must be integers, got {item!r}")
            raw.append(int(item))
    else:
        raise ValueError(f"{name} must be an int, slice, or sequence of ints, got {indices!r}")

    normalized: list[int] = []
    seen: set[int] = set()
    for idx in raw:
        resolved = idx + size if idx < 0 else idx
        if resolved < 0 or resolved >= size:
            raise IndexError(f"{name} index {idx} out of range for size {size}")
        if resolved in seen:
            raise ValueError(f"{name} contains duplicate index {resolved}")
        seen.add(resolved)
        normalized.append(resolved)
    return np.asarray(normalized, dtype=np.int64)


def _select_scalar_indices(
    axis_values: NDArray[np.float64],
    *,
    indices: IndexSelector | None,
    value_range: tuple[float | None, float | None] | None,
    targets: float | Sequence[float] | NDArray[np.float64] | None,
    unit_to_au: float,
    name: str,
    rtol: float,
    atol: float,
) -> NDArray[np.int64]:
    specified = sum(x is not None for x in (indices, value_range, targets))
    if specified > 1:
        raise ValueError(f"Specify at most one of {name}_indices, {name}_range, or {name}s")

    scale_floor = 0.0 if name == "field" else 1.0
    size = int(axis_values.size)
    if size == 0:
        raise ValueError(f"Cannot select {name} from an empty axis")
    if specified == 0:
        return np.arange(size, dtype=np.int64)

    if indices is not None:
        selected = _normalize_index_sequence(indices, size, f"{name}_indices")
    elif value_range is not None:
        if len(value_range) != 2:
            raise ValueError(f"{name}_range must be a (min, max) pair")
        lo_raw, hi_raw = value_range
        lo = None if lo_raw is None else float(lo_raw) * unit_to_au
        hi = None if hi_raw is None else float(hi_raw) * unit_to_au
        if lo is not None and not isfinite(lo):
            raise ValueError(f"{name}_range lower bound must be finite")
        if hi is not None and not isfinite(hi):
            raise ValueError(f"{name}_range upper bound must be finite")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"{name}_range lower bound ({lo_raw}) exceeds upper bound ({hi_raw})")
        mask = np.ones(size, dtype=bool)
        if lo is not None:
            tol_lo = atol + rtol * max(abs(lo), scale_floor)
            mask &= axis_values >= lo - tol_lo
        if hi is not None:
            tol_hi = atol + rtol * max(abs(hi), scale_floor)
            mask &= axis_values <= hi + tol_hi
        selected = np.asarray(np.flatnonzero(mask), dtype=np.int64)
    else:
        assert targets is not None
        if isinstance(targets, bool):
            raise ValueError(f"{name}s must not be a bool")
        arr = np.atleast_1d(np.asarray(targets, dtype=np.float64))
        if arr.ndim != 1 or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name}s must be a finite scalar or 1D sequence")
        chosen: list[int] = []
        seen: set[int] = set()
        for raw_target in arr:
            target = float(raw_target) * unit_to_au
            tol = atol + rtol * max(abs(target), scale_floor)
            matches = np.flatnonzero(np.abs(axis_values - target) <= tol)
            if matches.size == 0:
                raise ValueError(f"Requested {name} {raw_target:g} was not found within tolerance")
            if matches.size > 1:
                raise ValueError(f"Requested {name} {raw_target:g} matched {matches.size} grid points")
            idx = int(matches[0])
            if idx in seen:
                raise ValueError(f"Requested {name}s resolve to duplicate grid index {idx}")
            seen.add(idx)
            chosen.append(idx)
        selected = np.asarray(chosen, dtype=np.int64)

    if selected.size == 0:
        raise ValueError(f"{name.capitalize()} selection matched no points")
    return selected


def select_energy_indices(
    energies_au: NDArray[np.float64],
    *,
    initial_threshold_au: float = 0.0,
    energy_indices: IndexSelector | None = None,
    energy_range: tuple[float | None, float | None] | None = None,
    energies: float | Sequence[float] | NDArray[np.float64] | None = None,
    energy_unit: EnergyUnit = "au",
    energy_scope: EnergyScope = "total",
    rtol: float = 1.0e-9,
    atol: float = 1.0e-12,
) -> NDArray[np.int64]:
    """Return validated energy indices after unit conversion and scope adjustment."""
    if energy_scope not in ("total", "collision"):
        raise ValueError(f"energy_scope must be 'total' or 'collision', got {energy_scope!r}")
    factor = energy_to_au(1.0, energy_unit)
    reference = energies_au - initial_threshold_au if energy_scope == "collision" else energies_au
    return _select_scalar_indices(
        np.asarray(reference, dtype=np.float64),
        indices=energy_indices,
        value_range=energy_range,
        targets=energies,
        unit_to_au=factor,
        name="energy",
        rtol=rtol,
        atol=atol,
    )


def select_field_indices(
    strengths_au: NDArray[np.float64] | None,
    *,
    field_indices: IndexSelector | None = None,
    field_range: tuple[float | None, float | None] | None = None,
    fields: float | Sequence[float] | NDArray[np.float64] | None = None,
    field_unit: FieldUnit = "au",
    field_kind: str | None = None,
    rtol: float = 1.0e-9,
    atol: float = 1.0e-18,
) -> NDArray[np.int64] | None:
    """Return validated field indices for a FieldScanResult, or None for non-scan data."""
    has_filter = any(x is not None for x in (field_indices, field_range, fields))
    if strengths_au is None:
        if has_filter:
            raise ValueError("Field filters require a FieldScanResult or archived field scan")
        return None
    if field_kind is not None:
        validate_field_unit(field_unit, field_kind)
    factor = field_to_au(1.0, field_unit)
    return _select_scalar_indices(
        np.asarray(strengths_au, dtype=np.float64),
        indices=field_indices,
        value_range=field_range,
        targets=fields,
        unit_to_au=factor,
        name="field",
        rtol=rtol,
        atol=atol,
    )


def filter_blocks_by_partial_wave(
    blocks: Sequence[NormalizedBlock],
    *,
    J_max: float | None = None,
    J_values: Sequence[float] | None = None,
    M_max: float | None = None,
    M_values: Sequence[float] | None = None,
) -> tuple[NormalizedBlock, ...]:
    """Filter normalized blocks by total J (field-free/Delves) or projection M (electric SF)."""
    if J_max is not None and J_values is not None:
        raise ValueError("Specify at most one of J_max or J_values")
    if M_max is not None and M_values is not None:
        raise ValueError("Specify at most one of M_max or M_values")

    has_j = J_max is not None or J_values is not None
    has_m = M_max is not None or M_values is not None
    if not blocks or (not has_j and not has_m):
        return tuple(blocks)

    is_field_sf = blocks[0].representation in ("electric_sf", "magnetic_sf")
    if is_field_sf and has_j:
        raise ValueError("J_max / J_values cannot be used with external-field SF results; use M_max / M_values")
    if not is_field_sf and has_m:
        raise ValueError("M_max / M_values can only be used with external-field SF results; use J_max / J_values")

    if has_j:
        max_two_j = None if J_max is None else _to_doubled_int(J_max, "J_max")
        allowed_two_j = None if J_values is None else {_to_doubled_int(val, "J_values") for val in J_values}
        filtered = tuple(
            block
            for block in blocks
            if block.block_key.two_J is not None
            and (max_two_j is None or block.block_key.two_J <= max_two_j)
            and (allowed_two_j is None or block.block_key.two_J in allowed_two_j)
        )
    else:
        max_two_m = None if M_max is None else _to_doubled_int(abs(M_max), "M_max")
        allowed_two_m = None if M_values is None else {_to_doubled_int(val, "M_values") for val in M_values}
        filtered = tuple(
            block
            for block in blocks
            if block.block_key.two_M is not None
            and (max_two_m is None or abs(block.block_key.two_M) <= max_two_m)
            and (allowed_two_m is None or block.block_key.two_M in allowed_two_m)
        )

    if not filtered:
        raise ValueError("Partial-wave filter matched no scattering blocks")
    return filtered
