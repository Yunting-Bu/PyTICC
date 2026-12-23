"""Structured result containers and state/block descriptors for post-processing."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from pyticc.constants import (
    CrossSectionUnit,
    DCSUnit,
    EnergyUnit,
    FieldUnit,
    RateUnit,
    _cross_section_factor,
    _dcs_factor,
    _rate_factor,
    energy_from_au,
    field_from_au,
    validate_field_unit,
)

StateKind = Literal["closed_shell", "spin", "electric", "magnetic", "delves"]
StateFieldValue = int | float | str | None


def _format_half_int(two_value: int) -> str:
    return str(two_value // 2) if two_value % 2 == 0 else f"{two_value}/2"


@dataclass(frozen=True)
class StateKey:
    """Canonical hashable descriptor of one asymptotic internal scattering state."""

    kind: StateKind
    fields: tuple[tuple[str, StateFieldValue], ...]
    degeneracy: int = field(default=1, compare=False)
    threshold: float = field(default=0.0, compare=False)
    identical_pair: bool = field(default=False, compare=False)

    def as_dict(self) -> dict[str, StateFieldValue]:
        """Return quantum numbers as a plain dictionary."""
        return dict(self.fields)

    def get(self, key: str, default: StateFieldValue = None) -> StateFieldValue:
        """Look up one quantum-number field."""
        for name, value in self.fields:
            if name == key:
                return value
        return default

    def _format_monomer(self, suffix: str) -> str:
        data = self.as_dict()
        parts: list[str] = []
        if f"electronic_state{suffix}" in data and data[f"electronic_state{suffix}"] is not None:
            parts.append(f"state={data[f'electronic_state{suffix}']}")
        if f"v{suffix}" in data and data[f"v{suffix}"] is not None:
            parts.append(f"v={data[f'v{suffix}']}")
        if f"t{suffix}" in data and data[f"t{suffix}"] is not None:
            parts.append(f"t={data[f't{suffix}']}")
        if f"j{suffix}" in data and data[f"j{suffix}"] is not None:
            parts.append(f"j={data[f'j{suffix}']}")
        if f"two_f{suffix}" in data and data[f"two_f{suffix}"] is not None:
            parts.append(f"f={_format_half_int(int(data[f'two_f{suffix}']))}")
        if f"tau{suffix}" in data and data[f"tau{suffix}"] is not None:
            parts.append(f"tau={data[f'tau{suffix}']}")
        if f"parity{suffix}" in data and data[f"parity{suffix}"] is not None:
            parts.append(f"eps={int(data[f'parity{suffix}']):+d}")
        if f"two_m{suffix}" in data and data[f"two_m{suffix}"] is not None:
            parts.append(f"m={_format_half_int(int(data[f'two_m{suffix}']))}")
        if f"alpha{suffix}" in data and data[f"alpha{suffix}"] is not None:
            parts.append(f"alpha={data[f'alpha{suffix}']}")
        return "(" + ", ".join(parts) + ")"

    @property
    def label(self) -> str:
        """Return a compact human-readable label for tables and plot legends."""
        if self.kind == "delves":
            data = self.as_dict()
            return f"(a={data.get('a')}, v={data.get('v')}, j={data.get('j')})"
        data = self.as_dict()
        if (
            self.kind == "closed_shell"
            and data.get("j_X") == 0
            and data.get("v_X") is None
            and data.get("t_X") is None
            and data.get("electronic_state_X") is None
        ):
            return self._format_monomer("_Y")
        if self.kind == "spin" and data.get("two_f_X") == 0 and data.get("tau_X") == 0 and data.get("parity_X") == 1 and "v_X" not in data:
            return self._format_monomer("_Y")
        return f"X{self._format_monomer('_X')} Y{self._format_monomer('_Y')}"

    def __str__(self) -> str:
        return self.label


StateSelector = StateKey | Mapping[str, Any] | Callable[[StateKey], bool]


@dataclass(frozen=True)
class BlockKey:
    """Conserved quantum-number label identifying one scattering block."""

    two_J: int | None = None
    system_parity: int | None = None
    two_M: int | None = None
    molecule_exchange: int = 0
    reflection_symmetry: int = 0
    exchange_parity: int = 0
    electric_strength_au: float | None = None
    magnetic_strength_au: float | None = None

    @property
    def Jtot(self) -> float | None:
        return None if self.two_J is None else self.two_J / 2.0

    @property
    def M(self) -> float | None:
        return None if self.two_M is None else self.two_M / 2.0

    @property
    def label(self) -> str:
        parts: list[str] = []
        if self.electric_strength_au is not None:
            parts.append(f"E={self.electric_strength_au:.6g}au")
        if self.magnetic_strength_au is not None:
            parts.append(f"B={self.magnetic_strength_au:.6g}au")
        if self.two_J is not None:
            parts.append(f"J={_format_half_int(self.two_J)}")
        if self.system_parity is not None:
            parts.append(f"P={self.system_parity:+d}")
        if self.two_M is not None:
            parts.append(f"M={_format_half_int(self.two_M)}")
        if self.molecule_exchange:
            parts.append(f"eta={self.molecule_exchange:+d}")
        if self.reflection_symmetry:
            parts.append(f"sigma={self.reflection_symmetry:+d}")
        if self.exchange_parity:
            parts.append(f"exch={self.exchange_parity:+d}")
        return ", ".join(parts)

    def __str__(self) -> str:
        return self.label


def _convert_energy_array(values: NDArray[np.float64], unit: EnergyUnit) -> NDArray[np.float64]:
    if unit == "au":
        return np.asarray(values, dtype=np.float64)
    factor = energy_from_au(1.0, unit)
    return np.asarray(values, dtype=np.float64) * factor


def _convert_field_array(values: NDArray[np.float64] | None, unit: FieldUnit, kind: StateKind) -> NDArray[np.float64] | None:
    if values is None:
        return None
    if unit == "au":
        return np.asarray(values, dtype=np.float64)
    validate_field_unit(unit, kind)
    factor = field_from_au(1.0, unit)
    return np.asarray(values, dtype=np.float64) * factor


def _select_final_slice(
    final_states: tuple[StateKey, ...],
    values: NDArray[np.float64],
    axes: tuple[str, ...],
    selector: StateSelector,
) -> NDArray[np.float64]:
    from pyticc.postprocess.selection import resolve_states

    if "final" not in axes:
        raise ValueError("Result has no 'final' axis to slice")
    matched = resolve_states(final_states, selector, allow_multiple=False)
    idx = final_states.index(matched[0])
    axis = axes.index("final")
    return np.take(values, idx, axis=axis)


@dataclass(frozen=True)
class ProbabilityResult:
    """State-to-state transition, T-matrix, or capture probabilities per conserved block."""

    kind: Literal["transition", "tmatrix", "capture"]
    initial_state: StateKey
    final_states: tuple[StateKey, ...]
    blocks: tuple[BlockKey, ...]
    energies_au: NDArray[np.float64]
    collision_energies_au: NDArray[np.float64]
    values: NDArray[np.float64]
    axes: tuple[str, ...]
    n_initial_channels: NDArray[np.int64]
    average_initial: bool
    strengths_au: NDArray[np.float64] | None = None
    energy_mode: str = "total"
    warnings: tuple[str, ...] = ()

    def energies(self, unit: EnergyUnit = "au") -> NDArray[np.float64]:
        return _convert_energy_array(self.energies_au, unit)

    def collision_energies(self, unit: EnergyUnit = "au") -> NDArray[np.float64]:
        return _convert_energy_array(self.collision_energies_au, unit)

    def strengths(self, unit: FieldUnit = "au") -> NDArray[np.float64] | None:
        return _convert_field_array(self.strengths_au, unit, self.initial_state.kind)

    def for_state(self, selector: StateSelector) -> NDArray[np.float64]:
        """Return probability array for one final state."""
        return _select_final_slice(self.final_states, self.values, self.axes, selector)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "initial_state": self.initial_state.as_dict(),
            "final_states": [state.as_dict() for state in self.final_states],
            "blocks": [block.label for block in self.blocks],
            "axes": self.axes,
            "energies_au": self.energies_au,
            "collision_energies_au": self.collision_energies_au,
            "values": self.values,
            "n_initial_channels": self.n_initial_channels,
            "average_initial": self.average_initial,
            "strengths_au": self.strengths_au,
            "energy_mode": self.energy_mode,
            "warnings": self.warnings,
        }


@dataclass(frozen=True)
class ICSResult:
    """Integral cross sections with optional partial-wave decomposition."""

    kind: Literal["state_to_state", "total", "capture"]
    initial_state: StateKey
    final_states: tuple[StateKey, ...]
    energies_au: NDArray[np.float64]
    collision_energies_au: NDArray[np.float64]
    reduced_mass: float
    values: NDArray[np.float64]
    unit: CrossSectionUnit
    axes: tuple[str, ...]
    partial_waves: tuple[float, ...]
    by_partial_wave: NDArray[np.float64] | None = None
    by_partial_wave_axes: tuple[str, ...] = ()
    strengths_au: NDArray[np.float64] | None = None
    energy_mode: str = "total"
    warnings: tuple[str, ...] = ()

    def in_unit(self, unit: CrossSectionUnit) -> NDArray[np.float64]:
        """Return ICS values converted to ``unit``."""
        scale = _cross_section_factor(unit) / _cross_section_factor(self.unit)
        return np.asarray(self.values, dtype=np.float64) * scale

    def energies(self, unit: EnergyUnit = "au") -> NDArray[np.float64]:
        return _convert_energy_array(self.energies_au, unit)

    def collision_energies(self, unit: EnergyUnit = "au") -> NDArray[np.float64]:
        return _convert_energy_array(self.collision_energies_au, unit)

    def strengths(self, unit: FieldUnit = "au") -> NDArray[np.float64] | None:
        return _convert_field_array(self.strengths_au, unit, self.initial_state.kind)

    def for_state(self, selector: StateSelector) -> NDArray[np.float64]:
        """Return ICS array for one final state."""
        return _select_final_slice(self.final_states, self.values, self.axes, selector)

    def total(self) -> NDArray[np.float64]:
        """Sum cross sections over the ``final`` axis when present."""
        if "final" not in self.axes:
            return np.asarray(self.values, dtype=np.float64)
        return np.asarray(np.sum(self.values, axis=self.axes.index("final")), dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "initial_state": self.initial_state.as_dict(),
            "final_states": [state.as_dict() for state in self.final_states],
            "energies_au": self.energies_au,
            "collision_energies_au": self.collision_energies_au,
            "reduced_mass": self.reduced_mass,
            "values": self.values,
            "unit": self.unit,
            "axes": self.axes,
            "partial_waves": self.partial_waves,
            "by_partial_wave": self.by_partial_wave,
            "by_partial_wave_axes": self.by_partial_wave_axes,
            "strengths_au": self.strengths_au,
            "energy_mode": self.energy_mode,
            "warnings": self.warnings,
        }


@dataclass(frozen=True)
class DCSResult:
    """Differential cross sections on polar (and optional azimuthal) angle grids."""

    kind: Literal["state_to_state", "total"]
    initial_state: StateKey
    final_states: tuple[StateKey, ...]
    energies_au: NDArray[np.float64]
    collision_energies_au: NDArray[np.float64]
    theta: NDArray[np.float64]
    phi: NDArray[np.float64] | None
    values: NDArray[np.float64]
    unit: DCSUnit
    axes: tuple[str, ...]
    partial_waves: tuple[float, ...]
    strengths_au: NDArray[np.float64] | None = None
    incident_angle: tuple[float, float] | None = None
    azimuthal_average: bool = False
    reactive_angle: Literal["product", "reactant"] | None = None
    energy_mode: str = "total"
    warnings: tuple[str, ...] = ()

    def in_unit(self, unit: DCSUnit) -> NDArray[np.float64]:
        """Return DCS values converted to ``unit``."""
        scale = _dcs_factor(unit) / _dcs_factor(self.unit)
        return np.asarray(self.values, dtype=np.float64) * scale

    def energies(self, unit: EnergyUnit = "au") -> NDArray[np.float64]:
        return _convert_energy_array(self.energies_au, unit)

    def collision_energies(self, unit: EnergyUnit = "au") -> NDArray[np.float64]:
        return _convert_energy_array(self.collision_energies_au, unit)

    def strengths(self, unit: FieldUnit = "au") -> NDArray[np.float64] | None:
        return _convert_field_array(self.strengths_au, unit, self.initial_state.kind)

    def for_state(self, selector: StateSelector) -> NDArray[np.float64]:
        """Return DCS array for one final state."""
        return _select_final_slice(self.final_states, self.values, self.axes, selector)

    def integrate_ics(self, unit: CrossSectionUnit | None = None) -> NDArray[np.float64]:
        """Numerically integrate DCS over solid angle via trapezoidal rule."""
        values_au = np.asarray(self.values, dtype=np.float64) / _dcs_factor(self.unit)
        if "phi" in self.axes and self.phi is not None:
            phi_axis = self.axes.index("phi")
            if self.phi.size < 2:
                phi_integrated = 2.0 * np.pi * np.take(values_au, 0, axis=phi_axis)
            else:
                phi_integrated = np.trapezoid(values_au, self.phi, axis=phi_axis)
            theta_axis = self.axes.index("theta")
            if theta_axis > phi_axis:
                theta_axis -= 1
        else:
            phi_integrated = 2.0 * np.pi * values_au
            theta_axis = self.axes.index("theta")
        sin_theta = np.sin(self.theta)
        shape = [1] * phi_integrated.ndim
        shape[theta_axis] = self.theta.size
        integrated_au = np.trapezoid(phi_integrated * sin_theta.reshape(shape), self.theta, axis=theta_axis)
        if unit is None:
            default_map: dict[str, CrossSectionUnit] = {
                "au": "au",
                "bohr2/sr": "bohr2",
                "A2/sr": "A2",
                "angstrom2/sr": "angstrom2",
                "cm2/sr": "cm2",
                "m2/sr": "m2",
            }
            unit = default_map[self.unit]
        return np.asarray(integrated_au, dtype=np.float64) * _cross_section_factor(unit)


@dataclass(frozen=True)
class RateResult:
    """Single-energy collision rate K(E) or thermal Maxwell-Boltzmann rate k(T)."""

    kind: Literal["collision", "thermal"]
    initial_state: StateKey
    final_states: tuple[StateKey, ...]
    values: NDArray[np.float64]
    unit: RateUnit
    axes: tuple[str, ...]
    temperatures_K: NDArray[np.float64] | None = None
    energies_au: NDArray[np.float64] | None = None
    collision_energies_au: NDArray[np.float64] | None = None
    strengths_au: NDArray[np.float64] | None = None
    warnings: tuple[str, ...] = ()

    def in_unit(self, unit: RateUnit) -> NDArray[np.float64]:
        """Return rate values converted to ``unit``."""
        scale = _rate_factor(unit) / _rate_factor(self.unit)
        return np.asarray(self.values, dtype=np.float64) * scale

    def strengths(self, unit: FieldUnit = "au") -> NDArray[np.float64] | None:
        return _convert_field_array(self.strengths_au, unit, self.initial_state.kind)

    def for_state(self, selector: StateSelector) -> NDArray[np.float64]:
        """Return rate array for one final state."""
        return _select_final_slice(self.final_states, self.values, self.axes, selector)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "initial_state": self.initial_state.as_dict(),
            "final_states": [state.as_dict() for state in self.final_states],
            "values": self.values,
            "unit": self.unit,
            "axes": self.axes,
            "temperatures_K": self.temperatures_K,
            "energies_au": self.energies_au,
            "collision_energies_au": self.collision_energies_au,
            "strengths_au": self.strengths_au,
            "warnings": self.warnings,
        }
