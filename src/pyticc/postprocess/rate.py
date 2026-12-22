"""Collision rate coefficients K(E) = v * sigma(E) and thermal Maxwell-Boltzmann rates k(T)."""

from __future__ import annotations

from math import isfinite
from typing import Literal

import numpy as np
from loguru import logger
from numpy.typing import ArrayLike, NDArray

from pyticc.constants import K2AU, RateUnit, _cross_section_factor, rate_from_au
from pyticc.postprocess.schema import ICSResult, RateResult

QuadratureMode = Literal["log_trapezoid", "trapezoid"]


def collision_rate(ics_result: ICSResult, *, unit: RateUnit = "cm3/s") -> RateResult:
    """Compute single-energy collision rate coefficients K(E) = v * sigma(E)."""
    sigma_au = np.asarray(ics_result.values, dtype=np.float64) / _cross_section_factor(ics_result.unit)
    ecol = np.asarray(ics_result.collision_energies_au, dtype=np.float64)
    velocity = np.where(ecol > 0.0, np.sqrt(np.maximum(2.0 * ecol / ics_result.reduced_mass, 0.0)), 0.0)

    if "field" in ics_result.axes and ecol.ndim == 2:
        # Broadcast (n_field, ..., n_energy) against (n_field, n_energy)
        field_axis = ics_result.axes.index("field")
        energy_axis = ics_result.axes.index("energy")
        shape = [1] * sigma_au.ndim
        shape[field_axis] = ecol.shape[0]
        shape[energy_axis] = ecol.shape[1]
        v_broadcast = velocity.reshape(shape)
    else:
        energy_axis = ics_result.axes.index("energy")
        shape = [1] * sigma_au.ndim
        shape[energy_axis] = velocity.size
        v_broadcast = velocity.reshape(shape)

    k_au = v_broadcast * sigma_au
    return RateResult(
        kind="collision",
        initial_state=ics_result.initial_state,
        final_states=ics_result.final_states,
        values=rate_from_au(k_au, unit),
        unit=unit,
        axes=ics_result.axes,
        energies_au=ics_result.energies_au.copy(),
        collision_energies_au=ics_result.collision_energies_au.copy(),
        strengths_au=None if ics_result.strengths_au is None else ics_result.strengths_au.copy(),
        warnings=ics_result.warnings,
    )


def _integrate_thermal_1d(
    e_pos: NDArray[np.float64],
    sigma_au: NDArray[np.float64],
    reduced_mass: float,
    temps_K: NDArray[np.float64],
    quadrature: QuadratureMode,
    warn_truncation: bool,
) -> tuple[NDArray[np.float64], list[str]]:
    """Integrate sigma_au[..., n_energy] over positive ascending energies e_pos."""
    order = np.argsort(e_pos)
    e_sorted = e_pos[order]
    sigma_sorted = np.take(sigma_au, order, axis=-1)
    if e_sorted.size < 2:
        raise ValueError("Thermal rate integration requires at least 2 positive collision-energy points")
    if np.any(np.diff(e_sorted) <= 0.0):
        raise ValueError("Thermal rate integration requires strictly distinct positive collision energies")

    t_au = temps_K * K2AU
    warnings: list[str] = []
    if warn_truncation:
        x_min = e_sorted[0] / t_au
        x_max = e_sorted[-1] / t_au
        low_miss = 1.0 - (1.0 + x_min) * np.exp(-x_min)
        high_miss = (1.0 + x_max) * np.exp(-x_max)
        bad_low = np.flatnonzero(low_miss > 0.01)
        bad_high = np.flatnonzero(high_miss > 0.01)
        if bad_low.size:
            msg = (
                f"Thermal rate low-energy tail truncation exceeds 1% (max {float(np.max(low_miss[bad_low])):.1%}) "
                f"starting near T={float(temps_K[bad_low[0]]):g} K."
            )
            warnings.append(msg)
            logger.warning(msg)
        if bad_high.size:
            msg = (
                f"Thermal rate high-energy tail truncation exceeds 1% (max {float(np.max(high_miss[bad_high])):.1%}) "
                f"up to T={float(temps_K[bad_high[-1]]):g} K."
            )
            warnings.append(msg)
            logger.warning(msg)

    out = np.empty((*sigma_sorted.shape[:-1], temps_K.size), dtype=np.float64)
    if quadrature == "log_trapezoid":
        u = np.log(e_sorted)
        weight_base = e_sorted**2
        for t_idx, kbt in enumerate(t_au):
            prefactor = np.sqrt(8.0 / (np.pi * reduced_mass * kbt**3))
            kernel = weight_base * np.exp(-e_sorted / kbt)
            integrand = sigma_sorted * kernel
            out[..., t_idx] = prefactor * np.trapezoid(integrand, u, axis=-1)
    elif quadrature == "trapezoid":
        for t_idx, kbt in enumerate(t_au):
            prefactor = np.sqrt(8.0 / (np.pi * reduced_mass * kbt**3))
            kernel = e_sorted * np.exp(-e_sorted / kbt)
            integrand = sigma_sorted * kernel
            out[..., t_idx] = prefactor * np.trapezoid(integrand, e_sorted, axis=-1)
    else:
        raise ValueError(f"Unsupported quadrature {quadrature!r}; expected 'log_trapezoid' or 'trapezoid'")
    return out, warnings


def rate(
    ics_result: ICSResult,
    temperatures: float | ArrayLike,
    *,
    unit: RateUnit = "cm3/s",
    quadrature: QuadratureMode = "log_trapezoid",
    warn_truncation: bool = True,
) -> RateResult:
    """Compute Maxwell-Boltzmann thermal rate coefficients k(T) from an ``ICSResult``."""
    temps = np.atleast_1d(np.asarray(temperatures, dtype=np.float64))
    if temps.ndim != 1 or temps.size == 0 or not np.all(np.isfinite(temps)) or np.any(temps <= 0.0):
        raise ValueError("temperatures must be a positive finite scalar or 1D array in Kelvin")
    if not isfinite(ics_result.reduced_mass) or ics_result.reduced_mass <= 0.0:
        raise ValueError(f"ics_result.reduced_mass must be positive, got {ics_result.reduced_mass!r}")

    sigma_au = np.asarray(ics_result.values, dtype=np.float64) / _cross_section_factor(ics_result.unit)
    ecol = np.asarray(ics_result.collision_energies_au, dtype=np.float64)
    energy_axis = ics_result.axes.index("energy")
    warnings = list(ics_result.warnings)

    if "field" in ics_result.axes and ecol.ndim == 2:
        field_axis = ics_result.axes.index("field")
        sigma_moved = np.moveaxis(sigma_au, (field_axis, energy_axis), (0, -1))
        n_field = sigma_moved.shape[0]
        field_rates: list[NDArray[np.float64]] = []
        for f_idx in range(n_field):
            mask = np.isfinite(ecol[f_idx]) & (ecol[f_idx] > 0.0)
            e_pos = ecol[f_idx, mask]
            sig_pos = np.take(sigma_moved[f_idx], np.flatnonzero(mask), axis=-1)
            k_f, f_warnings = _integrate_thermal_1d(e_pos, sig_pos, ics_result.reduced_mass, temps, quadrature, warn_truncation)
            warnings.extend(f_warnings)
            field_rates.append(k_f)
        k_moved = np.stack(field_rates, axis=0)
        new_axes = tuple("temperature" if ax == "energy" else ax for ax in ics_result.axes)
        # Restore original axis order with energy -> temperature
        src_order = ["field"] + [ax for ax in new_axes if ax not in ("field", "temperature")] + ["temperature"]
        perm = [src_order.index(ax) for ax in new_axes]
        k_au = np.transpose(k_moved, perm)
    else:
        sigma_last = np.moveaxis(sigma_au, energy_axis, -1)
        mask = np.isfinite(ecol) & (ecol > 0.0)
        e_pos = ecol[mask]
        sig_pos = np.take(sigma_last, np.flatnonzero(mask), axis=-1)
        k_last, r_warnings = _integrate_thermal_1d(e_pos, sig_pos, ics_result.reduced_mass, temps, quadrature, warn_truncation)
        warnings.extend(r_warnings)
        k_au = np.moveaxis(k_last, -1, energy_axis)
        new_axes = tuple("temperature" if ax == "energy" else ax for ax in ics_result.axes)

    return RateResult(
        kind="thermal",
        initial_state=ics_result.initial_state,
        final_states=ics_result.final_states,
        values=rate_from_au(k_au, unit),
        unit=unit,
        axes=new_axes,
        temperatures_K=temps.copy(),
        strengths_au=None if ics_result.strengths_au is None else ics_result.strengths_au.copy(),
        warnings=tuple(dict.fromkeys(warnings)),
    )
