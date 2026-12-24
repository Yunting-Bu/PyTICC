"""Exact differential cross sections (DCS) for field-free SF, electric SF, and Delves reactive scattering."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite, sqrt
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import sph_harm_y

from pyticc.basis.angle import norm_reduced_wigner_d_half
from pyticc.constants import DCSUnit, EnergyUnit, FieldUnit, dcs_from_au
from pyticc.postprocess.adapters import (
    FIELD_SF_REPRESENTATIONS,
    NormalizedBlock,
    check_parity_completeness,
    normalize_results,
    recombine_electric_reflection,
    resolve_exchange_weights,
    slice_block_energies,
)
from pyticc.postprocess.ics import _resolve_mass
from pyticc.postprocess.probability import _collect_states, _prepare_dataset, _state_threshold
from pyticc.postprocess.schema import DCSResult, StateKey, StateSelector
from pyticc.postprocess.selection import EnergyScope, IndexSelector, resolve_states, select_energy_indices

DCSKind = Literal["state_to_state", "total"]
ReactiveAngle = Literal["product", "reactant"]
_INV_SQRT2 = 1.0 / sqrt(2.0)


def _validate_theta(theta: ArrayLike) -> NDArray[np.float64]:
    arr = np.atleast_1d(np.asarray(theta, dtype=np.float64))
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("theta must be a non-empty 1D array of finite angles in radians")
    if np.any(arr < 0.0) or np.any(arr > np.pi):
        raise ValueError("theta values must lie in [0, pi] radians")
    return arr


def _validate_phi(phi: float | ArrayLike) -> tuple[NDArray[np.float64], bool]:
    raw = np.asarray(phi, dtype=np.float64)
    scalar = raw.ndim == 0
    arr = np.atleast_1d(raw)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("phi must be a finite scalar or non-empty 1D array in radians")
    return arr, scalar


def _reduced_wigner_d_cached(
    cache: dict[tuple[int, int, int, bool], NDArray[np.float64]],
    two_J: int,
    two_Ki: int,
    two_Kf: int,
    theta: NDArray[np.float64],
    reversed_theta: bool,
) -> NDArray[np.float64]:
    key = (two_J, two_Ki, two_Kf, reversed_theta)
    cached = cache.get(key)
    if cached is not None:
        return cached
    angle = (np.pi - theta) if reversed_theta else theta
    vals = np.asarray(norm_reduced_wigner_d_half(two_J, two_Ki, two_Kf, angle), dtype=np.float64) / sqrt((two_J + 1) / 2.0)
    cache[key] = vals
    return vals


def _signed_K_components_field_free(two_J: int, parity: int, two_fXY: int, two_K: int, monomer_parity: int) -> tuple[tuple[int, float], ...]:
    if two_K == 0:
        return ((0, 1.0),)
    sign = parity * monomer_parity * (-1 if ((two_fXY - two_J) // 2) % 2 else 1)
    return ((two_K, _INV_SQRT2), (-two_K, sign * _INV_SQRT2))


def _signed_K_components_delves(Jtot: int, parity: int, two_K: int) -> tuple[tuple[int, float], ...]:
    if two_K == 0:
        return ((0, 1.0),)
    sign = parity * (-1 if Jtot % 2 else 1)
    return ((two_K, _INV_SQRT2), (-two_K, sign * _INV_SQRT2))


def _field_free_dcs(
    blocks: tuple[NormalizedBlock, ...],
    initial_state: StateKey,
    final_states: tuple[StateKey, ...],
    theta: NDArray[np.float64],
    reduced_mass: float,
    exchange_weights: tuple[float, float] | None,
) -> tuple[NDArray[np.float64], tuple[float, ...], list[str]]:
    weights, w_warnings = resolve_exchange_weights(blocks, exchange_weights)
    warnings = list(w_warnings)
    warnings.extend(check_parity_completeness(blocks))
    ident_factor = (1.0 + float(initial_state.identical_pair)) if blocks[0].block_key.molecule_exchange != 0 else 1.0

    final_index = {state: idx for idx, state in enumerate(final_states)}
    n_final = len(final_states)
    n_energy = int(blocks[0].Etot.size)
    n_theta = int(theta.size)
    init_th = _state_threshold(blocks, initial_state)
    g_i = float(initial_state.degeneracy)

    by_eta_J: dict[int, dict[int, list[NormalizedBlock]]] = {}
    all_two_J: set[int] = set()
    for block in blocks:
        eta = block.block_key.molecule_exchange
        two_J = block.block_key.two_J or 0
        all_two_J.add(two_J)
        by_eta_J.setdefault(eta, {}).setdefault(two_J, []).append(block)

    dcs_total = np.zeros((n_final, n_energy, n_theta), dtype=np.float64)
    wigner_cache: dict[tuple[int, int, int, bool], NDArray[np.float64]] = {}
    closed_any = False

    for eta, j_groups in by_eta_J.items():
        w_eta = weights.get(eta, 0.0)
        if w_eta == 0.0:
            continue
        for e_idx in range(n_energy):
            e_col = float(blocks[0].Etot[e_idx]) - init_th
            if e_col <= 0.0:
                closed_any = True
                continue
            k_i = sqrt(2.0 * reduced_mass * e_col)
            # Key: (f_idx, two_fXY_f, two_Kf, two_fXY_i, two_Ki) -> complex amplitude(theta)
            amplitudes: dict[tuple[int, int, int, int, int], NDArray[np.complex128]] = {}

            for two_J, j_blocks in sorted(j_groups.items()):
                T_signed: dict[tuple[int, int, int, int, int], complex] = {}
                for block in j_blocks:
                    open_idx = block.open_channel_indices[e_idx]
                    if open_idx.size == 0:
                        continue
                    cols_i = [pos for pos, ch_i in enumerate(open_idx) if block.channels[int(ch_i)].state == initial_state]
                    rows_f = [
                        (pos, final_index[block.channels[int(ch_i)].state])
                        for pos, ch_i in enumerate(open_idx)
                        if block.channels[int(ch_i)].state in final_index
                    ]
                    if not cols_i or not rows_f:
                        continue

                    assert block.L is not None and block.asymptotic_transform is not None
                    L_open = block.L[open_idx]
                    B_open = block.asymptotic_transform[np.ix_(open_idx, open_idx)]
                    row_positions = np.asarray([pos for pos, _ in rows_f], dtype=np.int64)
                    col_positions = np.asarray(cols_i, dtype=np.int64)
                    phase_left = np.exp(-0.5j * np.pi * L_open)
                    phase_right = np.exp(0.5j * np.pi * L_open)
                    B_f = B_open[row_positions, :] * phase_left[None, :]
                    B_i = B_open[col_positions, :] * phase_right[None, :]
                    T_SF = block.Smat[e_idx] - np.eye(open_idx.size, dtype=np.complex128)
                    T_hel_P = B_f @ T_SF @ B_i.T

                    parity = block.block_key.system_parity or 1
                    init_comps = []
                    for c_local, c_pos in enumerate(cols_i):
                        ch_i = block.channels[int(open_idx[c_pos])]
                        assert ch_i.two_fXY is not None and ch_i.two_K is not None and ch_i.monomer_parity is not None
                        comps = _signed_K_components_field_free(two_J, parity, ch_i.two_fXY, ch_i.two_K, ch_i.monomer_parity)
                        init_comps.append((c_local, ch_i.two_fXY, comps))

                    for r_local, (r_pos, f_idx) in enumerate(rows_f):
                        ch_f = block.channels[int(open_idx[r_pos])]
                        assert ch_f.two_fXY is not None and ch_f.two_K is not None and ch_f.monomer_parity is not None
                        f_comps = _signed_K_components_field_free(two_J, parity, ch_f.two_fXY, ch_f.two_K, ch_f.monomer_parity)
                        for c_local, two_fXY_i, i_comps in init_comps:
                            val = complex(T_hel_P[r_local, c_local])
                            if val == 0.0:
                                continue
                            for two_Kf, wf in f_comps:
                                for two_Ki, wi in i_comps:
                                    amp_key = (f_idx, ch_f.two_fXY, two_Kf, two_fXY_i, two_Ki)
                                    T_signed[amp_key] = T_signed.get(amp_key, 0.0j) + (wf * wi) * val

                prefactor = (two_J + 1) / (2.0j * k_i)
                for amp_key, t_val in T_signed.items():
                    if t_val == 0.0:
                        continue
                    _, _, two_Kf, _, two_Ki = amp_key
                    d_vals = _reduced_wigner_d_cached(wigner_cache, two_J, two_Ki, two_Kf, theta, reversed_theta=False)
                    contrib = (prefactor * t_val) * d_vals
                    prev = amplitudes.get(amp_key)
                    if prev is None:
                        amplitudes[amp_key] = contrib
                    else:
                        prev += contrib

            factor = (ident_factor * w_eta) / g_i
            for (f_idx, _, _, _, _), amp in amplitudes.items():
                dcs_total[f_idx, e_idx] += factor * (np.abs(amp) ** 2)

    if closed_any:
        warnings.append(f"Initial state {initial_state} is closed at one or more selected energies; DCS set to 0 there.")
    return dcs_total, tuple(sorted(two_J / 2.0 for two_J in all_two_J)), warnings


def _delves_dcs(
    blocks: tuple[NormalizedBlock, ...],
    initial_state: StateKey,
    final_states: tuple[StateKey, ...],
    theta: NDArray[np.float64],
    reduced_mass: float,
    reactive_angle: ReactiveAngle,
) -> tuple[NDArray[np.float64], tuple[float, ...], list[str]]:
    warnings = list(check_parity_completeness(blocks))
    final_index = {state: idx for idx, state in enumerate(final_states)}
    n_final = len(final_states)
    n_energy = int(blocks[0].Etot.size)
    n_theta = int(theta.size)
    init_th = _state_threshold(blocks, initial_state)
    a_i = int(initial_state.get("a"))  # type: ignore[arg-type]
    j_i = int(initial_state.get("j"))  # type: ignore[arg-type]
    j_i_phase = -1.0 if j_i % 2 else 1.0
    g_i = float(initial_state.degeneracy)

    by_J: dict[int, list[NormalizedBlock]] = {}
    for block in blocks:
        by_J.setdefault(block.block_key.two_J or 0, []).append(block)

    dcs_total = np.zeros((n_final, n_energy, n_theta), dtype=np.float64)
    wigner_cache: dict[tuple[int, int, int, bool], NDArray[np.float64]] = {}
    closed_any = False
    is_reactive_final = [int(state.get("a")) != a_i for state in final_states]  # type: ignore[arg-type]

    for e_idx in range(n_energy):
        e_col = float(blocks[0].Etot[e_idx]) - init_th
        if e_col <= 0.0:
            closed_any = True
            continue
        k_i = sqrt(2.0 * reduced_mass * e_col)
        amplitudes: dict[tuple[int, int, int], NDArray[np.complex128]] = {}

        for two_J, j_blocks in sorted(by_J.items()):
            Jtot = two_J // 2
            T_signed: dict[tuple[int, int, int], complex] = {}
            for block in j_blocks:
                open_idx = block.open_channel_indices[e_idx]
                if open_idx.size == 0:
                    continue
                cols_i = [pos for pos, ch_i in enumerate(open_idx) if block.channels[int(ch_i)].state == initial_state]
                rows_f = [
                    (pos, final_index[block.channels[int(ch_i)].state])
                    for pos, ch_i in enumerate(open_idx)
                    if block.channels[int(ch_i)].state in final_index
                ]
                if not cols_i or not rows_f:
                    continue

                S = block.Smat[e_idx]
                parity = block.block_key.system_parity or 1
                init_comps = []
                for c_pos in cols_i:
                    ch_i = block.channels[int(open_idx[c_pos])]
                    assert ch_i.two_K is not None
                    init_comps.append((c_pos, _signed_K_components_delves(Jtot, parity, ch_i.two_K)))

                for r_pos, f_idx in rows_f:
                    ch_f = block.channels[int(open_idx[r_pos])]
                    assert ch_f.two_K is not None
                    f_comps = _signed_K_components_delves(Jtot, parity, ch_f.two_K)
                    for c_pos, i_comps in init_comps:
                        s_val = complex(S[r_pos, c_pos])
                        t_hel = j_i_phase * (s_val - (j_i_phase if open_idx[r_pos] == open_idx[c_pos] else 0.0))
                        if t_hel == 0.0:
                            continue
                        for two_Kf, wf in f_comps:
                            for two_Ki, wi in i_comps:
                                amp_key = (f_idx, two_Kf, two_Ki)
                                T_signed[amp_key] = T_signed.get(amp_key, 0.0j) + (wf * wi) * t_hel

            prefactor = (two_J + 1) / (2.0j * k_i)
            for amp_key, t_val in T_signed.items():
                if t_val == 0.0:
                    continue
                f_idx, two_Kf, two_Ki = amp_key
                rev = reactive_angle == "product" and is_reactive_final[f_idx]
                d_vals = _reduced_wigner_d_cached(wigner_cache, two_J, two_Ki, two_Kf, theta, reversed_theta=rev)
                contrib = (prefactor * t_val) * d_vals
                prev = amplitudes.get(amp_key)
                if prev is None:
                    amplitudes[amp_key] = contrib
                else:
                    prev += contrib

        for (f_idx, _, _), amp in amplitudes.items():
            dcs_total[f_idx, e_idx] += (np.abs(amp) ** 2) / g_i

    if closed_any:
        warnings.append(f"Initial state {initial_state} is closed at one or more selected energies; DCS set to 0 there.")
    return dcs_total, tuple(sorted(two_J / 2.0 for two_J in by_J)), warnings


def _electric_dcs(
    blocks: tuple[NormalizedBlock, ...],
    initial_state: StateKey,
    final_states: tuple[StateKey, ...],
    theta: NDArray[np.float64],
    phi_arr: NDArray[np.float64],
    phi_is_scalar: bool,
    incident_angle: tuple[float, float],
    azimuthal_average: bool,
    reduced_mass: float,
    exchange_weights: tuple[float, float] | None,
) -> tuple[NDArray[np.float64], tuple[float, ...], NDArray[np.float64] | None, list[str]]:
    weights, w_warnings = resolve_exchange_weights(blocks, exchange_weights)
    warnings = list(w_warnings)
    ident_factor = (1.0 + float(initial_state.identical_pair)) if blocks[0].block_key.molecule_exchange != 0 else 1.0

    final_index = {state: idx for idx, state in enumerate(final_states)}
    n_final = len(final_states)
    n_energy = int(blocks[0].Etot.size)
    n_theta = int(theta.size)
    n_phi = int(phi_arr.size)
    theta_i, phi_i = incident_angle
    init_th = _state_threshold(blocks, initial_state)
    all_two_M = sorted({block.block_key.two_M or 0 for block in blocks})

    if not isfinite(init_th):
        shape = (n_final, n_energy, n_theta) if (azimuthal_average or phi_is_scalar) else (n_final, n_energy, n_theta, n_phi)
        out_phi = None if (azimuthal_average or phi_is_scalar) else phi_arr
        return np.zeros(shape, dtype=np.float64), tuple(m / 2.0 for m in all_two_M), out_phi, warnings

    by_eta: dict[int, list[NormalizedBlock]] = {}
    for block in blocks:
        by_eta.setdefault(block.block_key.molecule_exchange, []).append(block)

    use_phi_axis = not azimuthal_average and not phi_is_scalar
    out = np.zeros((n_final, n_energy, n_theta, n_phi) if use_phi_axis else (n_final, n_energy, n_theta), dtype=np.float64)
    y_out_cache: dict[tuple[int, int], NDArray[np.complex128]] = {}
    y_inc_cache: dict[tuple[int, int], complex] = {}
    closed_any = False

    def y_out(l_val: int, ml_val: int) -> NDArray[np.complex128]:
        key = (l_val, ml_val)
        cached = y_out_cache.get(key)
        if cached is not None:
            return cached
        if azimuthal_average:
            val = np.asarray(sph_harm_y(l_val, ml_val, theta, 0.0), dtype=np.complex128)
        elif phi_is_scalar:
            val = np.asarray(sph_harm_y(l_val, ml_val, theta, float(phi_arr[0])), dtype=np.complex128)
        else:
            val = np.asarray(sph_harm_y(l_val, ml_val, theta[:, None], phi_arr[None, :]), dtype=np.complex128)
        y_out_cache[key] = val
        return val

    def y_inc_conj(l_val: int, ml_val: int) -> complex:
        key = (l_val, ml_val)
        cached = y_inc_cache.get(key)
        if cached is not None:
            return cached
        val = complex(np.conj(sph_harm_y(l_val, ml_val, theta_i, phi_i)))
        y_inc_cache[key] = val
        return val

    for eta, e_blocks in by_eta.items():
        w_eta = weights.get(eta, 0.0)
        if w_eta == 0.0:
            continue
        factor = ident_factor * w_eta
        for e_idx in range(n_energy):
            e_col = float(blocks[0].Etot[e_idx]) - init_th
            if e_col <= 0.0:
                closed_any = True
                continue
            k_i = sqrt(2.0 * reduced_mass * e_col)
            prefactor = (2.0 * np.pi) / (1.0j * k_i)
            amp_shape = (n_theta, n_phi) if use_phi_axis else (n_theta,)

            if azimuthal_average:
                # Coherently combine parity partners (P=+1 and P=-1 in magnetic_sf) that share the same
                # (final_state, two_M) and thus the same outgoing m_l before averaging |f(theta, phi)|^2 over phi.
                f_amps_by_m: dict[tuple[int, int], NDArray[np.complex128]] = {}
                for block in e_blocks:
                    open_idx = block.open_channel_indices[e_idx]
                    if open_idx.size == 0:
                        continue
                    cols_i = [pos for pos, ch_i in enumerate(open_idx) if block.channels[int(ch_i)].state == initial_state]
                    if not cols_i:
                        continue
                    two_m_block = int(block.block_key.two_M or 0)
                    T = block.Smat[e_idx] - np.eye(open_idx.size, dtype=np.complex128)
                    cols_arr = np.asarray(cols_i, dtype=np.int64)
                    inc_vec = np.asarray(
                        [
                            (1.0j ** int(block.channels[int(open_idx[pos])].l))
                            * y_inc_conj(int(block.channels[int(open_idx[pos])].l), int(block.channels[int(open_idx[pos])].m_l))
                            for pos in cols_i
                        ],
                        dtype=np.complex128,
                    )
                    proj = T[:, cols_arr] @ inc_vec
                    for r_pos, ch_i in enumerate(open_idx):
                        ch_f = block.channels[int(ch_i)]
                        f_idx = final_index.get(ch_f.state)
                        if f_idx is None:
                            continue
                        coeff = prefactor * ((-1.0j) ** int(ch_f.l)) * proj[r_pos]
                        if coeff == 0.0:
                            continue
                        contrib = coeff * y_out(int(ch_f.l), int(ch_f.m_l))
                        amp_key = (f_idx, two_m_block)
                        prev = f_amps_by_m.get(amp_key)
                        if prev is None:
                            f_amps_by_m[amp_key] = np.array(contrib, dtype=np.complex128, copy=True)
                        else:
                            prev += contrib
                for (f_idx, _), amp in f_amps_by_m.items():
                    out[f_idx, e_idx] += factor * (np.abs(amp) ** 2)
            else:
                f_amps_full: dict[int, NDArray[np.complex128]] = {}
                for block in e_blocks:
                    open_idx = block.open_channel_indices[e_idx]
                    if open_idx.size == 0:
                        continue
                    cols_i = [pos for pos, ch_i in enumerate(open_idx) if block.channels[int(ch_i)].state == initial_state]
                    if not cols_i:
                        continue
                    T = block.Smat[e_idx] - np.eye(open_idx.size, dtype=np.complex128)
                    cols_arr = np.asarray(cols_i, dtype=np.int64)
                    inc_vec = np.asarray(
                        [
                            (1.0j ** int(block.channels[int(open_idx[pos])].l))
                            * y_inc_conj(int(block.channels[int(open_idx[pos])].l), int(block.channels[int(open_idx[pos])].m_l))
                            for pos in cols_i
                        ],
                        dtype=np.complex128,
                    )
                    proj = T[:, cols_arr] @ inc_vec
                    for r_pos, ch_i in enumerate(open_idx):
                        ch_f = block.channels[int(ch_i)]
                        f_idx = final_index.get(ch_f.state)
                        if f_idx is None:
                            continue
                        coeff = prefactor * ((-1.0j) ** int(ch_f.l)) * proj[r_pos]
                        if coeff == 0.0:
                            continue
                        contrib = coeff * y_out(int(ch_f.l), int(ch_f.m_l))
                        prev = f_amps_full.get(f_idx)
                        if prev is None:
                            f_amps_full[f_idx] = np.array(contrib, dtype=np.complex128, copy=True).reshape(amp_shape)
                        else:
                            prev += contrib
                for f_idx, amp in f_amps_full.items():
                    out[f_idx, e_idx] += factor * (np.abs(amp) ** 2)

    if closed_any:
        warnings.append(f"Initial state {initial_state} is closed at one or more selected energies; DCS set to 0 there.")
    out_phi = phi_arr if use_phi_axis else None
    return out, tuple(m / 2.0 for m in all_two_M), out_phi, warnings


def dcs(
    results: object,
    *,
    initial: StateSelector,
    final: StateSelector | None = None,
    kind: DCSKind = "state_to_state",
    theta: ArrayLike,
    phi: float | ArrayLike = 0.0,
    incident_angle: tuple[float, float] = (0.0, 0.0),
    azimuthal_average: bool = False,
    reactive_angle: ReactiveAngle = "product",
    unit: DCSUnit = "bohr2/sr",
    exchange_weights: tuple[float, float] | None = None,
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
) -> DCSResult:
    """Compute exact differential cross sections (field-free SF, electric SF, or Delves)."""
    if kind not in ("state_to_state", "total"):
        raise ValueError(f"Unsupported DCS kind {kind!r}; expected 'state_to_state' or 'total'")
    if reactive_angle not in ("product", "reactant"):
        raise ValueError(f"reactive_angle must be 'product' or 'reactant', got {reactive_angle!r}")

    dataset = normalize_results(results, reduced_mass=reduced_mass, masses=masses)
    if dataset.representation == "coupled_states":
        raise NotImplementedError(
            "Differential cross sections are not implemented for CS/NNCC (CoupledStatesResult); use exact close-coupling (Approx.EXACT) for DCS."
        )

    theta_arr = _validate_theta(theta)
    phi_arr, phi_is_scalar = _validate_phi(phi)
    if len(incident_angle) != 2:
        raise ValueError("incident_angle must be a (theta_i, phi_i) pair in radians")
    theta_i, phi_i = float(incident_angle[0]), float(incident_angle[1])
    if not (isfinite(theta_i) and isfinite(phi_i)) or theta_i < 0.0 or theta_i > np.pi:
        raise ValueError(f"incident_angle must satisfy 0 <= theta_i <= pi with finite phi_i, got {incident_angle!r}")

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
    if final is None:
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

        if dataset.representation in FIELD_SF_REPRESENTATIONS:
            vals_au, partial_waves, out_phi, grp_warnings = _electric_dcs(
                blocks,
                init_state,
                final_states,
                theta_arr,
                phi_arr,
                phi_is_scalar,
                (theta_i, phi_i),
                azimuthal_average,
                mu_i,
                exchange_weights,
            )
            inc_meta: tuple[float, float] | None = (theta_i, phi_i)
            react_meta: ReactiveAngle | None = None
        elif dataset.representation == "delves":
            vals_au, partial_waves, grp_warnings = _delves_dcs(blocks, init_state, final_states, theta_arr, mu_i, reactive_angle)
            out_phi = None
            inc_meta = None
            react_meta = reactive_angle
        else:
            vals_au, partial_waves, grp_warnings = _field_free_dcs(blocks, init_state, final_states, theta_arr, mu_i, exchange_weights)
            out_phi = None
            inc_meta = None
            react_meta = None
        warnings.extend(grp_warnings)

        if kind == "total":
            vals_au = np.sum(vals_au, axis=0)
            axes: tuple[str, ...] = ("energy", "theta", "phi") if out_phi is not None else ("energy", "theta")
        else:
            axes = ("final", "energy", "theta", "phi") if out_phi is not None else ("final", "energy", "theta")

        return DCSResult(
            kind=kind,
            initial_state=init_state,
            final_states=final_states,
            energies_au=blocks[0].Etot,
            collision_energies_au=blocks[0].Etot - init_th,
            theta=theta_arr,
            phi=out_phi,
            values=dcs_from_au(vals_au, unit),
            unit=unit,
            axes=axes,
            partial_waves=partial_waves,
            incident_angle=inc_meta,
            azimuthal_average=azimuthal_average if dataset.representation in FIELD_SF_REPRESENTATIONS else False,
            reactive_angle=react_meta,
            energy_mode=dataset.energy_mode,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    # Field scan (always electric_sf)
    field_vals: list[NDArray[np.float64]] = []
    etot_list: list[NDArray[np.float64]] = []
    ecol_list: list[NDArray[np.float64]] = []
    all_pw: set[float] = set()
    out_phi = None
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
        vals_au, pw_f, out_phi, grp_warnings = _electric_dcs(
            blocks,
            init_state,
            final_states,
            theta_arr,
            phi_arr,
            phi_is_scalar,
            (theta_i, phi_i),
            azimuthal_average,
            mu_i,
            exchange_weights,
        )
        warnings.extend(grp_warnings)
        all_pw.update(pw_f)
        if kind == "total":
            vals_au = np.sum(vals_au, axis=0)
        field_vals.append(vals_au)
        etot_list.append(blocks[0].Etot)
        ecol_list.append(blocks[0].Etot - init_th)

    if kind == "total":
        axes = ("field", "energy", "theta", "phi") if out_phi is not None else ("field", "energy", "theta")
    else:
        axes = ("field", "final", "energy", "theta", "phi") if out_phi is not None else ("field", "final", "energy", "theta")

    return DCSResult(
        kind=kind,
        initial_state=init_state,
        final_states=final_states,
        energies_au=np.stack(etot_list, axis=0),
        collision_energies_au=np.stack(ecol_list, axis=0),
        theta=theta_arr,
        phi=out_phi,
        values=dcs_from_au(np.stack(field_vals, axis=0), unit),
        unit=unit,
        axes=axes,
        partial_waves=tuple(sorted(all_pw)),
        strengths_au=strengths_au,
        incident_angle=(theta_i, phi_i),
        azimuthal_average=azimuthal_average,
        energy_mode=dataset.energy_mode,
        warnings=tuple(dict.fromkeys(warnings)),
    )
