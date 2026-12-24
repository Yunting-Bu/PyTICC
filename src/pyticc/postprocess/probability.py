"""State-to-state transition, T-matrix, and capture probabilities across all systems."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from pyticc.constants import EnergyUnit, FieldUnit
from pyticc.postprocess.adapters import (
    NormalizedBlock,
    NormalizedChannel,
    NormalizedDataset,
    normalize_results,
    recombine_electric_reflection,
    slice_block_energies,
)
from pyticc.postprocess.schema import BlockKey, ProbabilityResult, StateKey, StateSelector
from pyticc.postprocess.selection import (
    EnergyScope,
    IndexSelector,
    filter_blocks_by_partial_wave,
    resolve_states,
    select_energy_indices,
    select_field_indices,
)

ProbabilityKind = Literal["transition", "tmatrix", "capture"]


def _block_channels(block: NormalizedBlock) -> tuple[NormalizedChannel, ...]:
    if block.reflection_source_channels is not None and len(block.reflection_source_channels) > 0:
        return block.reflection_source_channels
    return block.channels


def _collect_states(blocks: Sequence[NormalizedBlock]) -> tuple[StateKey, ...]:
    seen: dict[StateKey, None] = {}
    for block in blocks:
        for ch in _block_channels(block):
            seen.setdefault(ch.state, None)
    return tuple(seen.keys())


def _state_threshold(blocks: Sequence[NormalizedBlock], state: StateKey) -> float:
    for block in blocks:
        for ch in _block_channels(block):
            if ch.state == state:
                return float(ch.E_int)
    return float("nan")


def _delves_identity(block: NormalizedBlock, open_idx: NDArray[np.int64]) -> NDArray[np.complex128]:
    phases = np.asarray([-1.0 if (block.channels[int(i)].j_rot or 0) % 2 else 1.0 for i in open_idx], dtype=np.complex128)
    return np.diag(phases)


def _compute_block_probs(
    block: NormalizedBlock,
    initial_state: StateKey,
    final_states: tuple[StateKey, ...],
    kind: ProbabilityKind,
    average_initial: bool,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    n_energy = int(block.Etot.size)
    n_final = len(final_states)
    final_index = {state: idx for idx, state in enumerate(final_states)}
    values = np.zeros((n_energy,) if kind == "capture" else (n_final, n_energy), dtype=np.float64)
    n_init = np.zeros(n_energy, dtype=np.int64)

    if block.representation == "coupled_states":
        for e_idx in range(n_energy):
            total_open_init = 0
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
                total_open_init += len(cols_i)
                S_bf = kb.Smat_BF[e_idx]
                cols_arr = np.asarray(cols_i, dtype=np.int64)
                if kind == "capture":
                    col_sums = np.sum(np.abs(S_bf[:, cols_arr]) ** 2, axis=0)
                    values[e_idx] += float(np.sum(1.0 - col_sums))
                else:
                    mat = S_bf - np.eye(S_bf.shape[0], dtype=np.complex128) if kind == "tmatrix" else S_bf
                    prob_mat = np.abs(mat[:, cols_arr]) ** 2
                    for row_pos, g_idx in enumerate(open_global):
                        f_pos = final_index.get(block.channels[int(g_idx)].state)
                        if f_pos is not None:
                            values[f_pos, e_idx] += float(np.sum(prob_mat[row_pos, :]))
            n_init[e_idx] = total_open_init
            if average_initial and total_open_init > 0:
                if kind == "capture":
                    values[e_idx] /= total_open_init
                else:
                    values[:, e_idx] /= total_open_init
        return values, n_init

    for e_idx in range(n_energy):
        open_idx = block.open_channel_indices[e_idx]
        if open_idx.size == 0:
            continue
        cols_i = [pos for pos, ch_i in enumerate(open_idx) if block.channels[int(ch_i)].state == initial_state]
        if not cols_i:
            continue
        n_init[e_idx] = len(cols_i)
        cols_arr = np.asarray(cols_i, dtype=np.int64)
        S = block.Smat[e_idx]
        if kind == "capture":
            col_sums = np.sum(np.abs(S[:, cols_arr]) ** 2, axis=0)
            total = float(np.sum(1.0 - col_sums))
            values[e_idx] = total / len(cols_i) if average_initial else total
        else:
            if kind == "tmatrix":
                ident = _delves_identity(block, open_idx) if block.representation == "delves" else np.eye(S.shape[0], dtype=np.complex128)
                mat = S - ident
            else:
                mat = S
            prob_mat = np.abs(mat[:, cols_arr]) ** 2
            for row_pos, ch_i in enumerate(open_idx):
                f_pos = final_index.get(block.channels[int(ch_i)].state)
                if f_pos is not None:
                    values[f_pos, e_idx] += float(np.sum(prob_mat[row_pos, :]))
            if average_initial:
                values[:, e_idx] /= len(cols_i)
    return values, n_init


def _resolve_initial_final(
    states: Sequence[StateKey],
    initial: StateSelector,
    final: StateSelector | None,
    kind: ProbabilityKind,
    molecule_exchange: int,
) -> tuple[StateKey, tuple[StateKey, ...]]:
    init_state = resolve_states(states, initial, allow_multiple=False, molecule_exchange=molecule_exchange, role="initial state")[0]
    if kind == "capture":
        if final is not None:
            raise ValueError("final must be None when kind='capture'")
        return init_state, ()
    if final is None:
        return init_state, tuple(dict.fromkeys(states))
    return init_state, resolve_states(states, final, allow_multiple=True, molecule_exchange=molecule_exchange, role="final state")


def _prepare_dataset(
    dataset: NormalizedDataset,
    *,
    field_indices: IndexSelector | None,
    field_range: tuple[float | None, float | None] | None,
    fields: float | Sequence[float] | NDArray[np.float64] | None,
    field_unit: FieldUnit,
    J_max: float | None,
    J_values: Sequence[float] | None,
    M_max: float | None,
    M_values: Sequence[float] | None,
) -> tuple[NDArray[np.float64] | None, tuple[tuple[NormalizedBlock, ...], ...]]:
    if dataset.is_field_scan:
        selected_f = select_field_indices(
            dataset.strengths_au,
            field_indices=field_indices,
            field_range=field_range,
            fields=fields,
            field_unit=field_unit,
            field_kind="magnetic" if dataset.representation == "magnetic_sf" else "electric",
        )
        assert dataset.strengths_au is not None and selected_f is not None
        strengths = dataset.strengths_au[selected_f]
        groups = tuple(
            filter_blocks_by_partial_wave(
                dataset.blocks_by_field[int(i)],
                J_max=J_max,
                J_values=J_values,
                M_max=M_max,
                M_values=M_values,
            )
            for i in selected_f
        )
        return strengths, groups

    if any(x is not None for x in (field_indices, field_range, fields)):
        raise ValueError("Field filters require a FieldScanResult or archived field scan")
    filtered = filter_blocks_by_partial_wave(dataset.blocks, J_max=J_max, J_values=J_values, M_max=M_max, M_values=M_values)
    return None, (filtered,)


def probability(
    results: object,
    *,
    initial: StateSelector,
    final: StateSelector | None = None,
    kind: ProbabilityKind = "transition",
    average_initial: bool = True,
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
) -> ProbabilityResult:
    """Compute state-to-state transition, T-matrix, or capture probabilities per conserved block."""
    if kind not in ("transition", "tmatrix", "capture"):
        raise ValueError(f"Unsupported probability kind {kind!r}; expected 'transition', 'tmatrix', or 'capture'")

    dataset = normalize_results(results, reduced_mass=reduced_mass, masses=masses)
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
    init_state, final_states = _resolve_initial_final(all_states, initial, final, kind, dataset.molecule_exchange)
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
        etot = blocks[0].Etot
        ecol = etot - init_th
        block_keys = tuple(b.block_key for b in blocks)
        n_block = len(blocks)
        n_energy = int(etot.size)
        if kind == "capture":
            values = np.empty((n_block, n_energy), dtype=np.float64)
            axes: tuple[str, ...] = ("block", "energy")
        else:
            values = np.empty((n_block, len(final_states), n_energy), dtype=np.float64)
            axes = ("block", "final", "energy")
        n_init = np.empty((n_block, n_energy), dtype=np.int64)
        for b_idx, block in enumerate(blocks):
            vals_b, ni_b = _compute_block_probs(block, init_state, final_states, kind, average_initial)
            values[b_idx] = vals_b
            n_init[b_idx] = ni_b
        return ProbabilityResult(
            kind=kind,
            initial_state=init_state,
            final_states=final_states,
            blocks=block_keys,
            energies_au=etot,
            collision_energies_au=ecol,
            values=values,
            axes=axes,
            n_initial_channels=n_init,
            average_initial=average_initial,
            energy_mode=dataset.energy_mode,
            warnings=tuple(warnings),
        )

    # Field scan: pre-slice energies and recombine reflection per field
    recombined_groups: list[tuple[NormalizedBlock, ...]] = []
    etot_list: list[NDArray[np.float64]] = []
    ecol_list: list[NDArray[np.float64]] = []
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
        recombined_groups.append(blocks)
        etot_list.append(blocks[0].Etot)
        ecol_list.append(blocks[0].Etot - init_th)

    assert n_energy_ref is not None
    # Align block keys across fields (dropping electric_strength_au so block axis is shared)
    template_keys: list[BlockKey] = []
    seen_keys: set[BlockKey] = set()
    for group in recombined_groups:
        for b in group:
            shared = BlockKey(
                two_J=b.block_key.two_J,
                system_parity=b.block_key.system_parity,
                two_M=b.block_key.two_M,
                molecule_exchange=b.block_key.molecule_exchange,
                reflection_symmetry=b.block_key.reflection_symmetry,
                exchange_parity=b.block_key.exchange_parity,
            )
            if shared not in seen_keys:
                seen_keys.add(shared)
                template_keys.append(shared)
    n_field = len(recombined_groups)
    n_block = len(template_keys)
    key_pos = {key: idx for idx, key in enumerate(template_keys)}
    if kind == "capture":
        values = np.zeros((n_field, n_block, n_energy_ref), dtype=np.float64)
        axes = ("field", "block", "energy")
    else:
        values = np.zeros((n_field, n_block, len(final_states), n_energy_ref), dtype=np.float64)
        axes = ("field", "block", "final", "energy")
    n_init = np.zeros((n_field, n_block, n_energy_ref), dtype=np.int64)
    for f_idx, group in enumerate(recombined_groups):
        for block in group:
            shared = BlockKey(
                two_J=block.block_key.two_J,
                system_parity=block.block_key.system_parity,
                two_M=block.block_key.two_M,
                molecule_exchange=block.block_key.molecule_exchange,
                reflection_symmetry=block.block_key.reflection_symmetry,
                exchange_parity=block.block_key.exchange_parity,
            )
            b_idx = key_pos[shared]
            vals_b, ni_b = _compute_block_probs(block, init_state, final_states, kind, average_initial)
            values[f_idx, b_idx] = vals_b
            n_init[f_idx, b_idx] = ni_b

    return ProbabilityResult(
        kind=kind,
        initial_state=init_state,
        final_states=final_states,
        blocks=tuple(template_keys),
        energies_au=np.stack(etot_list, axis=0),
        collision_energies_au=np.stack(ecol_list, axis=0),
        values=values,
        axes=axes,
        n_initial_channels=n_init,
        average_initial=average_initial,
        strengths_au=strengths_au,
        energy_mode=dataset.energy_mode,
        warnings=tuple(dict.fromkeys(warnings)),
    )
