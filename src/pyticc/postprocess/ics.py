"""Integral cross sections (ICS) across field-free, CS/NNCC, electric SF, and Delves systems."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import sph_harm_y

from pyticc.constants import CrossSectionUnit, EnergyUnit, FieldUnit, cross_section_from_au
from pyticc.postprocess.adapters import (
    FIELD_SF_REPRESENTATIONS,
    NormalizedBlock,
    check_parity_completeness,
    normalize_results,
    recombine_electric_reflection,
    resolve_exchange_weights,
    slice_block_energies,
)
from pyticc.postprocess.probability import _collect_states, _delves_identity, _prepare_dataset, _state_threshold
from pyticc.postprocess.schema import ICSResult, StateKey, StateSelector
from pyticc.postprocess.selection import EnergyScope, IndexSelector, resolve_states, select_energy_indices

ICSKind = Literal["state_to_state", "total", "capture"]


def _resolve_mass(blocks: tuple[NormalizedBlock, ...], initial_state: StateKey) -> float:
    for block in blocks:
        mu = block.reduced_mass_for_state(initial_state)
        if mu is not None:
            return float(mu)
    if blocks and blocks[0].representation == "delves":
        raise ValueError("Missing atomic masses (masses=(mA, mB, mC)) required to compute Delves ICS; pass masses=...")
    raise ValueError("Missing reduced_mass required to compute ICS; pass reduced_mass=...")


def _validate_incident_angle(incident_angle: tuple[float, float] | None, is_electric: bool) -> tuple[float, float] | None:
    if incident_angle is None:
        return None
    if not is_electric:
        raise ValueError("incident_angle is only supported for external-field SF results")
    if len(incident_angle) != 2:
        raise ValueError("incident_angle must be a (theta_i, phi_i) pair in radians")
    theta_i, phi_i = float(incident_angle[0]), float(incident_angle[1])
    if not (isfinite(theta_i) and isfinite(phi_i)) or theta_i < 0.0 or theta_i > np.pi:
        raise ValueError(f"incident_angle must satisfy 0 <= theta_i <= pi with finite phi_i, got {incident_angle!r}")
    return (theta_i, phi_i)


def _block_ics_matrix(
    block: NormalizedBlock,
    initial_state: StateKey,
    final_states: tuple[StateKey, ...],
    kind: ICSKind,
    reduced_mass: float,
    incident_angle: tuple[float, float] | None,
) -> tuple[NDArray[np.float64], list[str]]:
    """Return unscaled (no J/exchange factor) ICS in bohr^2 for one block."""
    n_energy = int(block.Etot.size)
    n_final = len(final_states)
    final_index = {state: idx for idx, state in enumerate(final_states)}
    out = np.zeros((n_energy,) if kind == "capture" else (n_final, n_energy), dtype=np.float64)
    init_th = _state_threshold((block,), initial_state)
    warnings: list[str] = []
    if not isfinite(init_th):
        return out, warnings

    g_i = float(initial_state.degeneracy)
    is_electric = block.representation in FIELD_SF_REPRESENTATIONS
    closed_any = False

    for e_idx in range(n_energy):
        e_col = float(block.Etot[e_idx]) - init_th
        if e_col <= 0.0:
            closed_any = True
            continue
        k2 = 2.0 * reduced_mass * e_col

        if block.representation == "coupled_states":
            two_j = block.block_key.two_J or 0
            prefactor = np.pi * (two_j + 1) / (g_i * k2)
            for kb in block.k_blocks:
                open_global = kb.open_channel_indices[e_idx]
                if open_global.size == 0:
                    continue
                owned_set = set(kb.owned_channel_indices)
                cols_i = [
                    local_pos
                    for local_pos, g_idx in enumerate(open_global)
                    if int(g_idx) in owned_set and block.channels[int(g_idx)].state == initial_state
                ]
                if not cols_i:
                    continue
                cols_arr = np.asarray(cols_i, dtype=np.int64)
                S_bf = kb.Smat_BF[e_idx]
                if kind == "capture":
                    col_sums = np.sum(np.abs(S_bf[:, cols_arr]) ** 2, axis=0)
                    out[e_idx] += prefactor * float(np.sum(1.0 - col_sums))
                else:
                    T_bf = S_bf - np.eye(S_bf.shape[0], dtype=np.complex128)
                    sq = np.abs(T_bf[:, cols_arr]) ** 2
                    for row_pos, g_idx in enumerate(open_global):
                        f_pos = final_index.get(block.channels[int(g_idx)].state)
                        if f_pos is not None:
                            out[f_pos, e_idx] += prefactor * float(np.sum(sq[row_pos, :]))
            continue

        open_idx = block.open_channel_indices[e_idx]
        if open_idx.size == 0:
            continue
        cols_i = [pos for pos, ch_i in enumerate(open_idx) if block.channels[int(ch_i)].state == initial_state]
        if not cols_i:
            continue
        cols_arr = np.asarray(cols_i, dtype=np.int64)
        S = block.Smat[e_idx]

        if is_electric and incident_angle is not None:
            theta_i, phi_i = incident_angle
            ls_i = np.asarray([block.channels[int(open_idx[pos])].l for pos in cols_i], dtype=np.int64)
            mls_i = np.asarray([block.channels[int(open_idx[pos])].m_l for pos in cols_i], dtype=np.int64)
            inc_weights = (1.0j**ls_i) * np.conj(sph_harm_y(ls_i, mls_i, theta_i, phi_i))
            prefactor = (4.0 * np.pi**2) / k2
            if kind == "capture":
                s_sub = S[:, cols_arr]
                deficit = np.eye(len(cols_i), dtype=np.complex128) - s_sub.conj().T @ s_sub
                out[e_idx] += prefactor * float(np.real(np.conj(inc_weights) @ deficit @ inc_weights))
            else:
                T = S - np.eye(S.shape[0], dtype=np.complex128)
                amp_vec = T[:, cols_arr] @ inc_weights
                sq = np.abs(amp_vec) ** 2
                for row_pos, ch_i in enumerate(open_idx):
                    f_pos = final_index.get(block.channels[int(ch_i)].state)
                    if f_pos is not None:
                        out[f_pos, e_idx] += prefactor * float(sq[row_pos])
            continue

        if is_electric:
            prefactor = np.pi / k2
        else:
            two_j = block.block_key.two_J or 0
            prefactor = np.pi * (two_j + 1) / (g_i * k2)

        if kind == "capture":
            col_sums = np.sum(np.abs(S[:, cols_arr]) ** 2, axis=0)
            out[e_idx] += prefactor * float(np.sum(1.0 - col_sums))
        else:
            ident = _delves_identity(block, open_idx) if block.representation == "delves" else np.eye(S.shape[0], dtype=np.complex128)
            T = S - ident
            sq = np.abs(T[:, cols_arr]) ** 2
            for row_pos, ch_i in enumerate(open_idx):
                f_pos = final_index.get(block.channels[int(ch_i)].state)
                if f_pos is not None:
                    out[f_pos, e_idx] += prefactor * float(np.sum(sq[row_pos, :]))

    if closed_any:
        warnings.append(f"Initial state {initial_state} is closed at one or more selected energies; cross section set to 0 there.")
    return out, warnings


def _sum_group_ics(
    blocks: tuple[NormalizedBlock, ...],
    initial_state: StateKey,
    final_states: tuple[StateKey, ...],
    kind: ICSKind,
    reduced_mass: float,
    exchange_weights: tuple[float, float] | None,
    incident_angle: tuple[float, float] | None,
    return_partial_waves: bool,
) -> tuple[NDArray[np.float64], tuple[float, ...], NDArray[np.float64] | None, list[str]]:
    weights, w_warnings = resolve_exchange_weights(blocks, exchange_weights)
    warnings = list(w_warnings)
    warnings.extend(check_parity_completeness(blocks))
    is_electric = blocks[0].representation in FIELD_SF_REPRESENTATIONS
    ident_factor = (1.0 + float(initial_state.identical_pair)) if blocks[0].block_key.molecule_exchange != 0 else 1.0

    pw_keys = sorted({(b.block_key.two_M if is_electric else b.block_key.two_J) or 0 for b in blocks})
    pw_pos = {val: idx for idx, val in enumerate(pw_keys)}
    n_pw = len(pw_keys)
    n_energy = int(blocks[0].Etot.size)
    n_final = len(final_states)

    if kind == "capture":
        by_pw = np.zeros((n_pw, n_energy), dtype=np.float64)
    else:
        by_pw = np.zeros((n_pw, n_final, n_energy), dtype=np.float64)

    for block in blocks:
        eta = block.block_key.molecule_exchange
        w_eta = weights.get(eta, 0.0)
        if w_eta == 0.0:
            continue
        factor = ident_factor * w_eta
        pw_val = (block.block_key.two_M if is_electric else block.block_key.two_J) or 0
        contrib, b_warnings = _block_ics_matrix(block, initial_state, final_states, kind, reduced_mass, incident_angle)
        warnings.extend(b_warnings)
        by_pw[pw_pos[pw_val]] += factor * contrib

    summed = np.sum(by_pw, axis=0)
    partial_waves = tuple(val / 2.0 for val in pw_keys)
    return summed, partial_waves, (by_pw if return_partial_waves else None), warnings


def ics(
    results: object,
    *,
    initial: StateSelector,
    final: StateSelector | None = None,
    kind: ICSKind = "state_to_state",
    unit: CrossSectionUnit = "bohr2",
    exchange_weights: tuple[float, float] | None = None,
    incident_angle: tuple[float, float] | None = None,
    energy_indices: IndexSelector | None = None,
    energy_range: tuple[float | None, float | None] | None = None,
    energies: float | Sequence[float] | NDArray[np.float64] | None = None,
    energy_unit: EnergyUnit = "au",
    energy_scope: EnergyScope = "total",
    field_indices: IndexSelector | None = None,
    field_range: tuple[float | None, float | None] | None = None,
    fields: float | Sequence[float] | NDArray[np.float64] | None = None,
    field_unit: FieldUnit = "au",
    J_max: float | None = None,
    J_values: Sequence[float] | None = None,
    M_max: float | None = None,
    M_values: Sequence[float] | None = None,
    reduced_mass: float | None = None,
    masses: tuple[float, float, float] | None = None,
    return_partial_waves: bool = True,
) -> ICSResult:
    """Compute integral cross sections (state-to-state, total, or capture) across PyTICC systems."""
    if kind not in ("state_to_state", "total", "capture"):
        raise ValueError(f"Unsupported ICS kind {kind!r}; expected 'state_to_state', 'total', or 'capture'")

    dataset = normalize_results(results, reduced_mass=reduced_mass, masses=masses)
    is_electric = dataset.representation in FIELD_SF_REPRESENTATIONS
    checked_angle = _validate_incident_angle(incident_angle, is_electric)

    strengths_au, field_groups = _prepare_dataset(
        dataset,
        field_indices=field_indices,
        field_range=field_range,
        fields=fields,
        field_unit=field_unit,
        J_max=J_max,
        J_values=J_values,
        M_max=M_max,
        M_values=M_values,
    )

    all_states = _collect_states([b for group in field_groups for b in group])
    init_state = resolve_states(all_states, initial, allow_multiple=False, molecule_exchange=dataset.molecule_exchange, role="initial state")[0]
    if kind == "capture":
        if final is not None:
            raise ValueError("final must be None when kind='capture'")
        final_states: tuple[StateKey, ...] = ()
    elif final is None:
        final_states = tuple(dict.fromkeys(all_states))
    else:
        final_states = resolve_states(all_states, final, allow_multiple=True, molecule_exchange=dataset.molecule_exchange, role="final state")

    mu_i = _resolve_mass(field_groups[0], init_state)
    warnings: list[str] = []

    if not dataset.is_field_scan:
        raw_blocks = field_groups[0]
        init_th = _state_threshold(raw_blocks, init_state)
        sel_e = select_energy_indices(
            raw_blocks[0].Etot,
            initial_threshold_au=init_th,
            energy_indices=energy_indices,
            energy_range=energy_range,
            energies=energies,
            energy_unit=energy_unit,
            energy_scope=energy_scope,
        )
        sliced = tuple(slice_block_energies(b, sel_e) for b in raw_blocks)
        blocks, rec_warnings = recombine_electric_reflection(sliced)
        warnings.extend(rec_warnings)
        summed_au, partial_waves, by_pw_au, grp_warnings = _sum_group_ics(
            blocks,
            init_state,
            final_states,
            kind,
            mu_i,
            exchange_weights,
            checked_angle,
            return_partial_waves,
        )
        warnings.extend(grp_warnings)

        if kind == "total":
            values_au = np.sum(summed_au, axis=0)
            by_pw_out = None if by_pw_au is None else np.sum(by_pw_au, axis=1)
            axes: tuple[str, ...] = ("energy",)
            pw_axes: tuple[str, ...] = ("partial_wave", "energy") if return_partial_waves else ()
        elif kind == "capture":
            values_au = summed_au
            by_pw_out = by_pw_au
            axes = ("energy",)
            pw_axes = ("partial_wave", "energy") if return_partial_waves else ()
        else:
            values_au = summed_au
            by_pw_out = by_pw_au
            axes = ("final", "energy")
            pw_axes = ("partial_wave", "final", "energy") if return_partial_waves else ()

        return ICSResult(
            kind=kind,
            initial_state=init_state,
            final_states=final_states,
            energies_au=blocks[0].Etot,
            collision_energies_au=blocks[0].Etot - init_th,
            reduced_mass=mu_i,
            values=cross_section_from_au(values_au, unit),
            unit=unit,
            axes=axes,
            partial_waves=partial_waves,
            by_partial_wave=None if by_pw_out is None else cross_section_from_au(by_pw_out, unit),
            by_partial_wave_axes=pw_axes,
            energy_mode=dataset.energy_mode,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    # Field scan path
    field_values: list[NDArray[np.float64]] = []
    field_by_pw: list[NDArray[np.float64] | None] = []
    etot_list: list[NDArray[np.float64]] = []
    ecol_list: list[NDArray[np.float64]] = []
    all_pw: set[float] = set()
    pw_tuples: list[tuple[float, ...]] = []
    n_energy_ref: int | None = None

    for f_idx, raw_blocks in enumerate(field_groups):
        init_th = _state_threshold(raw_blocks, init_state)
        sel_e = select_energy_indices(
            raw_blocks[0].Etot,
            initial_threshold_au=init_th,
            energy_indices=energy_indices,
            energy_range=energy_range,
            energies=energies,
            energy_unit=energy_unit,
            energy_scope=energy_scope,
        )
        if n_energy_ref is None:
            n_energy_ref = int(sel_e.size)
        elif int(sel_e.size) != n_energy_ref:
            raise ValueError(
                f"Energy filter produced {sel_e.size} points at field index {f_idx}, expected {n_energy_ref}; "
                "use energy_indices or filter one field at a time."
            )
        sliced = tuple(slice_block_energies(b, sel_e) for b in raw_blocks)
        blocks, rec_warnings = recombine_electric_reflection(sliced)
        warnings.extend(rec_warnings)
        summed_au, pw_f, by_pw_au, grp_warnings = _sum_group_ics(
            blocks,
            init_state,
            final_states,
            kind,
            mu_i,
            exchange_weights,
            checked_angle,
            return_partial_waves,
        )
        warnings.extend(grp_warnings)
        all_pw.update(pw_f)
        pw_tuples.append(pw_f)
        if kind == "total":
            field_values.append(np.sum(summed_au, axis=0))
            field_by_pw.append(None if by_pw_au is None else np.sum(by_pw_au, axis=1))
        else:
            field_values.append(summed_au)
            field_by_pw.append(by_pw_au)
        etot_list.append(blocks[0].Etot)
        ecol_list.append(blocks[0].Etot - init_th)

    sorted_pw = tuple(sorted(all_pw))
    pw_map = {val: idx for idx, val in enumerate(sorted_pw)}
    stacked_values = np.stack(field_values, axis=0)
    by_pw_stacked: NDArray[np.float64] | None = None
    if return_partial_waves:
        assert n_energy_ref is not None
        tail_shape = (n_energy_ref,) if kind in ("total", "capture") else (len(final_states), n_energy_ref)
        by_pw_stacked = np.zeros((len(field_values), len(sorted_pw), *tail_shape), dtype=np.float64)
        for f_idx, (pw_f, arr) in enumerate(zip(pw_tuples, field_by_pw, strict=True)):
            assert arr is not None
            for local_pw, pw_val in enumerate(pw_f):
                by_pw_stacked[f_idx, pw_map[pw_val]] = arr[local_pw]

    if kind in ("total", "capture"):
        axes = ("field", "energy")
        pw_axes = ("field", "partial_wave", "energy") if return_partial_waves else ()
    else:
        axes = ("field", "final", "energy")
        pw_axes = ("field", "partial_wave", "final", "energy") if return_partial_waves else ()

    return ICSResult(
        kind=kind,
        initial_state=init_state,
        final_states=final_states,
        energies_au=np.stack(etot_list, axis=0),
        collision_energies_au=np.stack(ecol_list, axis=0),
        reduced_mass=mu_i,
        values=cross_section_from_au(stacked_values, unit),
        unit=unit,
        axes=axes,
        partial_waves=sorted_pw,
        by_partial_wave=None if by_pw_stacked is None else cross_section_from_au(by_pw_stacked, unit),
        by_partial_wave_axes=pw_axes,
        strengths_au=strengths_au,
        energy_mode=dataset.energy_mode,
        warnings=tuple(dict.fromkeys(warnings)),
    )
