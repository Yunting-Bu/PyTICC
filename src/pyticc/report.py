from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias, cast

import numpy as np

from pyticc._report_channels import ReportBasis as ReportBasis
from pyticc._report_channels import (
    _fs_electric_atom_two_j,
    _fs_electric_notes,
    _fs_magnetic_notes,
    _is_atom_state,
    _state_columns,
    _state_value,
    _table,
)
from pyticc._report_channels import channels as channels
from pyticc._report_channels import k_blocks as k_blocks
from pyticc._report_channels import open_closed as open_closed
from pyticc._report_channels import rovib_levels as rovib_levels
from pyticc._report_channels import spin_levels as spin_levels
from pyticc.basis.channel import Channel, ChannelBasis
from pyticc.constants import AU2CM, AU2KVCM, magnetic_field_from_au
from pyticc.quantum import doubled
from pyticc.result import CoupledStatesResult, ReactiveScatteringResult, ScatteringResult
from pyticc.spin import ElectricChannelBasis, MagneticChannelBasis, SpinChannelBasis
from pyticc.system import MolInnerState

if TYPE_CHECKING:
    from pyticc.scattering.scan import FieldScanResult

QuantumSelection: TypeAlias = int | range | Sequence[int] | None
EnergySelection: TypeAlias = int | slice | Sequence[int] | None


def _selection(value: QuantumSelection, name: str) -> set[int] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, range, integer sequence, or None")
    if isinstance(value, int):
        return {value}
    if isinstance(value, str | bytes):
        raise TypeError(f"{name} must be an integer, range, integer sequence, or None")
    try:
        values = tuple(value)
    except TypeError as error:
        raise TypeError(f"{name} must be an integer, range, integer sequence, or None") from error
    if any(not isinstance(item, int) or isinstance(item, bool) for item in values):
        raise TypeError(f"{name} must contain only integers")
    return set(values)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _energy_indices(selection: EnergySelection, size: int) -> tuple[int, ...]:
    available = np.arange(size, dtype=np.int64)
    if selection is None:
        return tuple(int(index) for index in available)
    if isinstance(selection, bool):
        raise TypeError("energy_indices must be an integer, slice, integer sequence, or None")
    if isinstance(selection, int):
        selection = [selection]
    if isinstance(selection, str | bytes):
        raise TypeError("energy_indices must be an integer, slice, integer sequence, or None")
    try:
        selected = np.atleast_1d(available[selection])
    except (IndexError, TypeError) as error:
        raise type(error)(f"Invalid energy_indices {selection!r}: {error}") from error
    return tuple(int(index) for index in selected)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _level(state: MolInnerState) -> int | None:
    """Index of a triatomic contracted state or a diatomic vibrational state."""
    return state.t if state.t is not None else state.v


def _matches_state(state: MolInnerState, electronic: set[int] | None, v: set[int] | None, j: set[int] | None) -> bool:
    return (electronic is None or state.electronic_state in electronic) and (v is None or _level(state) in v) and (j is None or state.j in j)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _orbital_angular_momentum(value: float) -> str:
    rounded = round(value)
    if not np.isclose(value, rounded, rtol=0.0, atol=1.0e-8):
        return f"{value:.8f}"
    return str(rounded)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _reject_filters(context: str, filters: Sequence[tuple[str, object]]) -> None:
    selected = [name for name, value in filters if value is not None]
    if selected:
        raise ValueError(f"Filters {', '.join(selected)} do not apply to {context} results")


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _smatrix_spin(result: ScatteringResult | CoupledStatesResult, energy_indices: EnergySelection, block_index: int | None = None) -> str:
    """Format a unified spin-resolved S matrix in its asymptotic SF basis."""
    basis = cast(SpinChannelBasis, result.basis)
    has_nuc = basis.monomer_X.has_nuclear_spin or basis.monomer_Y.has_nuclear_spin
    ang = "f" if has_nuc else "j"
    label = f"molecule_exchange={basis.molecule_exchange:+d}; X/Y label canonical state pairs\n" if basis.molecule_exchange else ""
    if basis.molecule_exchange and basis.n_channel == 0:
        return label + "No allowed channels in this molecule-exchange block."
    matrices, open_indices, angular_momenta = _field_free_data(result, block_index)

    def side_headers(prime: str) -> list[str]:
        cols: list[str] = []
        if basis.monomer_X.is_diatom:
            cols.append(f"v_X{prime}")
        cols.extend([f"{ang}_X{prime}", f"tau_X{prime}", f"epsilon_X{prime}"])
        if basis.monomer_Y.is_diatom:
            cols.append(f"v_Y{prime}")
        cols.extend([f"{ang}_Y{prime}", f"tau_Y{prime}", f"epsilon_Y{prime}", f"{ang}_XY{prime}", f"L{prime}"])
        return cols

    def side_values(ch, L_val: float) -> list[str]:
        bx = basis.monomer_X.blocks[ch.block_X]
        by = basis.monomer_Y.blocks[ch.block_Y]
        vals: list[str] = []
        if basis.monomer_X.is_diatom:
            vals.append(str(bx.v))
        vals.extend([str(bx.two_f / 2), str(ch.tau_X), str(bx.parity)])
        if basis.monomer_Y.is_diatom:
            vals.append(str(by.v))
        vals.extend([str(by.two_f / 2), str(ch.tau_Y), str(by.parity), str(ch.two_fXY / 2), f"{L_val:.8f}"])
        return vals

    rows: list[list[str]] = []
    for energy_index in _energy_indices(energy_indices, result.Etot.size):
        indices = open_indices[energy_index]
        matrix = matrices[energy_index]
        L_values = angular_momenta[energy_index]
        for incoming, incoming_global in enumerate(indices):
            initial = basis[int(incoming_global)]
            for outgoing, outgoing_global in enumerate(indices):
                final = basis[int(outgoing_global)]
                value = matrix[outgoing, incoming]
                rows.append(
                    [f"{result.Etot[energy_index] * AU2CM:.8f}"]
                    + side_values(initial, float(L_values[incoming]))
                    + side_values(final, float(L_values[outgoing]))
                    + [f"{value.real:.16E}", f"{value.imag:.16E}"]
                )
    headers = ["Etot/cm-1", *side_headers(""), *side_headers("'"), "Re(S)", "Im(S)"]
    return label + _table(headers, rows)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _matches_fs_electric(
    basis: ElectricChannelBasis,
    channel,
    two_j_X: set[int] | None,
    two_m_X: set[int] | None,
    alpha_X: set[int] | None,
    two_m_Y: set[int] | None,
    alpha_Y: set[int] | None,
    l: set[int] | None,  # noqa: E741 - l is the conventional end-over-end angular momentum.
    m_l: set[int] | None,
) -> bool:
    return (
        (two_j_X is None or _fs_electric_atom_two_j(basis, channel) in two_j_X)
        and (two_m_X is None or channel.two_m_X in two_m_X)
        and (alpha_X is None or channel.alpha_X in alpha_X)
        and (two_m_Y is None or channel.two_m_Y in two_m_Y)
        and (alpha_Y is None or channel.alpha_Y in alpha_Y)
        and (l is None or channel.l in l)
        and (m_l is None or channel.m_l in m_l)
    )


def _smatrix_fs_electric(
    result: ScatteringResult,
    energy_indices: EnergySelection,
    *,
    two_j_X: QuantumSelection = None,
    two_m_X: QuantumSelection = None,
    alpha_X: QuantumSelection = None,
    two_m_Y: QuantumSelection = None,
    alpha_Y: QuantumSelection = None,
    l: QuantumSelection = None,  # noqa: E741 - l is the conventional end-over-end angular momentum.
    m_l: QuantumSelection = None,
    two_j_X_prime: QuantumSelection = None,
    two_m_X_prime: QuantumSelection = None,
    alpha_X_prime: QuantumSelection = None,
    two_m_Y_prime: QuantumSelection = None,
    alpha_Y_prime: QuantumSelection = None,
    l_prime: QuantumSelection = None,
    m_l_prime: QuantumSelection = None,
) -> str:
    basis = cast(ElectricChannelBasis, result.basis)
    show_atom_j = basis.is_atom_diatom and not basis.monomer_X.monomer.has_nuclear_spin
    if basis.reflection_symmetry and any(x is not None for x in (two_m_X, two_m_Y, m_l, two_m_X_prime, two_m_Y_prime, m_l_prime)):
        raise ValueError("Signed projection filters require unadapted channels. Reconstruct both reflection sectors first.")
    initial_filters = (
        _selection(two_j_X, "two_j_X"),
        _selection(two_m_X, "two_m_X"),
        _selection(alpha_X, "alpha_X"),
        _selection(two_m_Y, "two_m_Y"),
        _selection(alpha_Y, "alpha_Y"),
        _selection(l, "l"),
        _selection(m_l, "m_l"),
    )
    final_filters = (
        _selection(two_j_X_prime, "two_j_X_prime"),
        _selection(two_m_X_prime, "two_m_X_prime"),
        _selection(alpha_X_prime, "alpha_X_prime"),
        _selection(two_m_Y_prime, "two_m_Y_prime"),
        _selection(alpha_Y_prime, "alpha_Y_prime"),
        _selection(l_prime, "l_prime"),
        _selection(m_l_prime, "m_l_prime"),
    )
    if basis.n_channel > 0:
        if any(item is not None for item in initial_filters) and not any(_matches_fs_electric(basis, ch, *initial_filters) for ch in basis):
            raise ValueError("The initial electric-field selection does not match any channel")
        if any(item is not None for item in final_filters) and not any(_matches_fs_electric(basis, ch, *final_filters) for ch in basis):
            raise ValueError("The final electric-field selection does not match any channel")

    rows: list[list[str]] = []
    for energy_index in _energy_indices(energy_indices, result.Etot.size):
        indices = result.open_channel_indices[energy_index]
        matrix = result.Smat[energy_index]
        for incoming, incoming_global in enumerate(indices):
            initial = basis[int(incoming_global)]
            if not _matches_fs_electric(basis, initial, *initial_filters):
                continue
            for outgoing, outgoing_global in enumerate(indices):
                final = basis[int(outgoing_global)]
                if not _matches_fs_electric(basis, final, *final_filters):
                    continue
                value = matrix[outgoing, incoming]
                rows.append(
                    [
                        f"{result.Etot[energy_index] * AU2CM:.8f}",
                        f"{_fs_electric_atom_two_j(basis, initial) / 2:g}" if show_atom_j else str(initial.alpha_X),
                        f"{initial.m_X:g}",
                        str(initial.alpha_Y),
                        f"{initial.m_Y:g}",
                        str(initial.l),
                        str(initial.m_l),
                        f"{_fs_electric_atom_two_j(basis, final) / 2:g}" if show_atom_j else str(final.alpha_X),
                        f"{final.m_X:g}",
                        str(final.alpha_Y),
                        f"{final.m_Y:g}",
                        str(final.l),
                        str(final.m_l),
                        f"{value.real:.16E}",
                        f"{value.imag:.16E}",
                    ]
                )
    x_label = "j_X" if show_atom_j else "alpha_X"
    table = _table(
        (
            "Etot/cm-1",
            x_label,
            "m_X",
            "alpha_Y",
            "m_Y",
            "l",
            "m_l",
            f"{x_label}'",
            "m_X'",
            "alpha_Y'",
            "m_Y'",
            "l'",
            "m_l'",
            "Re(S)",
            "Im(S)",
        ),
        rows,
    )
    return "\n".join(_fs_electric_notes(basis)) + "\n" + table


def _matches_fs_magnetic(
    channel,
    two_m_X: set[int] | None,
    alpha_X: set[int] | None,
    two_m_Y: set[int] | None,
    alpha_Y: set[int] | None,
    l: set[int] | None,  # noqa: E741
    m_l: set[int] | None,
) -> bool:
    return (
        (two_m_X is None or channel.two_m_X in two_m_X)
        and (alpha_X is None or channel.alpha_X in alpha_X)
        and (two_m_Y is None or channel.two_m_Y in two_m_Y)
        and (alpha_Y is None or channel.alpha_Y in alpha_Y)
        and (l is None or channel.l in l)
        and (m_l is None or channel.m_l in m_l)
    )


def _smatrix_fs_magnetic(
    result: ScatteringResult,
    energy_indices: EnergySelection,
    *,
    two_m_X: QuantumSelection = None,
    alpha_X: QuantumSelection = None,
    two_m_Y: QuantumSelection = None,
    alpha_Y: QuantumSelection = None,
    l: QuantumSelection = None,  # noqa: E741
    m_l: QuantumSelection = None,
    two_m_X_prime: QuantumSelection = None,
    alpha_X_prime: QuantumSelection = None,
    two_m_Y_prime: QuantumSelection = None,
    alpha_Y_prime: QuantumSelection = None,
    l_prime: QuantumSelection = None,
    m_l_prime: QuantumSelection = None,
) -> str:
    basis = cast(MagneticChannelBasis, result.basis)
    initial_filters = (
        _selection(two_m_X, "two_m_X"),
        _selection(alpha_X, "alpha_X"),
        _selection(two_m_Y, "two_m_Y"),
        _selection(alpha_Y, "alpha_Y"),
        _selection(l, "l"),
        _selection(m_l, "m_l"),
    )
    final_filters = (
        _selection(two_m_X_prime, "two_m_X_prime"),
        _selection(alpha_X_prime, "alpha_X_prime"),
        _selection(two_m_Y_prime, "two_m_Y_prime"),
        _selection(alpha_Y_prime, "alpha_Y_prime"),
        _selection(l_prime, "l_prime"),
        _selection(m_l_prime, "m_l_prime"),
    )
    if basis.n_channel > 0:
        if any(item is not None for item in initial_filters) and not any(_matches_fs_magnetic(ch, *initial_filters) for ch in basis):
            raise ValueError("The initial magnetic-field selection does not match any channel")
        if any(item is not None for item in final_filters) and not any(_matches_fs_magnetic(ch, *final_filters) for ch in basis):
            raise ValueError("The final magnetic-field selection does not match any channel")

    def side_values(channel) -> list[str]:
        return [
            f"{channel.m_X:g}",
            str(channel.parity_X),
            str(channel.alpha_X),
            f"{channel.m_Y:g}",
            str(channel.parity_Y),
            str(channel.alpha_Y),
            str(channel.l),
            str(channel.m_l),
        ]

    base_headers = ("m_X", "eps_X", "alpha_X", "m_Y", "eps_Y", "alpha_Y", "l", "m_l")
    headers = ("Etot/cm-1", *base_headers, *(f"{name}'" for name in base_headers), "Re(S)", "Im(S)")
    rows: list[list[str]] = []
    for energy_index in _energy_indices(energy_indices, result.Etot.size):
        indices = result.open_channel_indices[energy_index]
        matrix = result.Smat[energy_index]
        for incoming, incoming_global in enumerate(indices):
            initial = basis[int(incoming_global)]
            if not _matches_fs_magnetic(initial, *initial_filters):
                continue
            for outgoing, outgoing_global in enumerate(indices):
                final = basis[int(outgoing_global)]
                if not _matches_fs_magnetic(final, *final_filters):
                    continue
                value = matrix[outgoing, incoming]
                rows.append(
                    [
                        f"{result.Etot[energy_index] * AU2CM:.8f}",
                        *side_values(initial),
                        *side_values(final),
                        f"{value.real:.16E}",
                        f"{value.imag:.16E}",
                    ]
                )
    return "\n".join(_fs_magnetic_notes(basis)) + "\n" + _table(headers, rows)


def _matches_delves(
    qns: tuple[int, int, int, int],
    arrangement: set[int] | None,
    v: set[int] | None,
    j: set[int] | None,
    K: set[int] | None,
) -> bool:
    a_value, v_value, j_value, K_value = qns
    return (
        (arrangement is None or a_value in arrangement)
        and (v is None or v_value in v)
        and (j is None or j_value in j)
        and (K is None or K_value in K)
    )


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _smatrix_delves(
    result: ReactiveScatteringResult,
    energy_indices: EnergySelection,
    *,
    arrangement: QuantumSelection,
    v: QuantumSelection,
    j: QuantumSelection,
    K: QuantumSelection,
    arrangement_prime: QuantumSelection,
    v_prime: QuantumSelection,
    j_prime: QuantumSelection,
    K_prime: QuantumSelection,
) -> str:
    initial_filters = (
        _selection(arrangement, "arrangement"),
        _selection(v, "v"),
        _selection(j, "j"),
        _selection(K, "K"),
    )
    final_filters = (
        _selection(arrangement_prime, "arrangement_prime"),
        _selection(v_prime, "v_prime"),
        _selection(j_prime, "j_prime"),
        _selection(K_prime, "K_prime"),
    )
    if not any(_matches_delves(qns, *initial_filters) for qns in result.basis.qns):
        raise ValueError("The initial Delves selection does not match any channel")
    if not any(_matches_delves(qns, *final_filters) for qns in result.basis.qns):
        raise ValueError("The final Delves selection does not match any channel")

    rows: list[list[str]] = []
    for energy_index in _energy_indices(energy_indices, result.Etot.size):
        indices = result.open_channel_indices[energy_index]
        matrix = result.Smat[energy_index]
        for incoming, incoming_global in enumerate(indices):
            initial = result.basis.qns[int(incoming_global)]
            if not _matches_delves(initial, *initial_filters):
                continue
            for outgoing, outgoing_global in enumerate(indices):
                final = result.basis.qns[int(outgoing_global)]
                if not _matches_delves(final, *final_filters):
                    continue
                value = matrix[outgoing, incoming]
                rows.append(
                    [
                        f"{result.Etot[energy_index] * AU2CM:.8f}",
                        *(str(number) for number in initial),
                        *(str(number) for number in final),
                        f"{value.real:.16E}",
                        f"{value.imag:.16E}",
                    ]
                )
    return _table(("Etot/cm-1", "a", "v", "j", "K", "a'", "v'", "j'", "K'", "Re(S)", "Im(S)"), rows)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _field_free_data(
    result: ScatteringResult | CoupledStatesResult,
    block_index: int | None,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    if isinstance(result, ScatteringResult):
        if block_index is not None:
            raise ValueError("block_index is only valid for coupled-states results")
        open_indices = result.open_channel_indices
        angular_momenta = tuple(result.L[indices] for indices in open_indices)
        return result.Smat, open_indices, angular_momenta

    if block_index is None:
        if len(result.blocks) != 1:
            raise ValueError("block_index is required when a coupled-states result has more than one K block")
        block_index = 0
    try:
        block_result = result.blocks[block_index]
    except IndexError as error:
        raise IndexError(f"block_index {block_index} is outside the available K blocks") from error
    local_positions = {global_index: local_index for local_index, global_index in enumerate(block_result.block.channel_indices)}
    angular_momenta = tuple(
        np.asarray([block_result.L[local_positions[int(global_index)]] for global_index in indices]) for indices in block_result.open_channel_indices
    )
    return block_result.Smat_asymptotic, block_result.open_channel_indices, angular_momenta


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _smatrix_atom_diatom(
    result: ScatteringResult | CoupledStatesResult,
    energy_indices: EnergySelection,
    *,
    state: QuantumSelection,
    v: QuantumSelection,
    j: QuantumSelection,
    state_prime: QuantumSelection,
    v_prime: QuantumSelection,
    j_prime: QuantumSelection,
    block_index: int | None,
) -> str:
    basis = cast(ChannelBasis, result.basis)
    internal_states: list[MolInnerState] = []
    for channel in basis:
        states = tuple(state_value for state_value in (channel.mis_X, channel.mis_Y) if not _is_atom_state(state_value))
        if len(states) != 1 or _level(states[0]) is None:
            raise ValueError("The atom-diatom S-matrix report requires one molecular internal state per channel")
        internal_states.append(states[0])

    initial_filters = (_selection(state, "state"), _selection(v, "v"), _selection(j, "j"))
    final_filters = (
        _selection(state_prime, "state_prime"),
        _selection(v_prime, "v_prime"),
        _selection(j_prime, "j_prime"),
    )
    if not any(_matches_state(value, *initial_filters) for value in internal_states):
        raise ValueError("The initial-state selection does not match any channel")
    if not any(_matches_state(value, *final_filters) for value in internal_states):
        raise ValueError("The final-state selection does not match any channel")

    matrices, open_indices, angular_momenta = _field_free_data(result, block_index)
    include_electronic_state = any(value.electronic_state is not None for value in internal_states)
    headers = ["Etot/cm-1"]
    if include_electronic_state:
        headers.append("state")
    level = "t" if any(x.t is not None for x in internal_states) else "v"
    headers.extend((level, "j", "L"))
    if include_electronic_state:
        headers.append("state'")
    headers.extend((level + "'", "j'", "L'", "Re(S)", "Im(S)"))

    rows: list[list[str]] = []
    for energy_index in _energy_indices(energy_indices, result.Etot.size):
        indices = open_indices[energy_index]
        L_values = angular_momenta[energy_index]
        matrix = matrices[energy_index]
        for incoming, incoming_global in enumerate(indices):
            initial = internal_states[int(incoming_global)]
            if not _matches_state(initial, *initial_filters):
                continue
            for outgoing, outgoing_global in enumerate(indices):
                final = internal_states[int(outgoing_global)]
                if not _matches_state(final, *final_filters):
                    continue
                value = matrix[outgoing, incoming]
                row = [f"{result.Etot[energy_index] * AU2CM:.8f}"]
                if include_electronic_state:
                    row.append(str(initial.electronic_state))
                row.extend((str(_level(initial)), str(initial.j), _orbital_angular_momentum(float(L_values[incoming]))))
                if include_electronic_state:
                    row.append(str(final.electronic_state))
                row.extend(
                    (
                        str(_level(final)),
                        str(final.j),
                        _orbital_angular_momentum(float(L_values[outgoing])),
                        f"{value.real:.16E}",
                        f"{value.imag:.16E}",
                    )
                )
                rows.append(row)
    return _table(headers, rows)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _smatrix_diatom_diatom(
    result: ScatteringResult | CoupledStatesResult,
    energy_indices: EnergySelection,
    *,
    state_X: QuantumSelection,
    v_X: QuantumSelection,
    j_X: QuantumSelection,
    state_Y: QuantumSelection,
    v_Y: QuantumSelection,
    j_Y: QuantumSelection,
    j_couple: QuantumSelection,
    state_X_prime: QuantumSelection,
    v_X_prime: QuantumSelection,
    j_X_prime: QuantumSelection,
    state_Y_prime: QuantumSelection,
    v_Y_prime: QuantumSelection,
    j_Y_prime: QuantumSelection,
    j_couple_prime: QuantumSelection,
    block_index: int | None,
) -> str:
    basis = cast(ChannelBasis, result.basis)
    if any(_level(channel.mis_X) is None or _level(channel.mis_Y) is None for channel in basis):
        raise ValueError("The diatom-diatom S-matrix report requires two molecular internal states per channel")
    if basis.molecule_exchange and basis.n_channel == 0:
        return "No allowed channels in this molecule-exchange block."

    initial_X = (_selection(state_X, "state_X"), _selection(v_X, "v_X"), _selection(j_X, "j_X"))
    initial_Y = (_selection(state_Y, "state_Y"), _selection(v_Y, "v_Y"), _selection(j_Y, "j_Y"))
    initial_j_couple = _selection(j_couple, "j_couple")
    final_X = (
        _selection(state_X_prime, "state_X_prime"),
        _selection(v_X_prime, "v_X_prime"),
        _selection(j_X_prime, "j_X_prime"),
    )
    final_Y = (
        _selection(state_Y_prime, "state_Y_prime"),
        _selection(v_Y_prime, "v_Y_prime"),
        _selection(j_Y_prime, "j_Y_prime"),
    )
    final_j_couple = _selection(j_couple_prime, "j_couple_prime")

    def matches(channel: Channel, X_filters: tuple[set[int] | None, ...], Y_filters: tuple[set[int] | None, ...], coupled: set[int] | None) -> bool:
        return (
            _matches_state(channel.mis_X, *X_filters)
            and _matches_state(channel.mis_Y, *Y_filters)
            and (coupled is None or channel.j_couple in coupled)
        )

    if not any(matches(channel, initial_X, initial_Y, initial_j_couple) for channel in basis):
        raise ValueError("The initial diatom-diatom selection does not match any channel")
    if not any(matches(channel, final_X, final_Y, final_j_couple) for channel in basis):
        raise ValueError("The final diatom-diatom selection does not match any channel")

    matrices, open_indices, angular_momenta = _field_free_data(result, block_index)
    columns_X = _state_columns([c.mis_X for c in basis], "_X")
    columns_Y = _state_columns([c.mis_Y for c in basis], "_Y")
    names = [name for name, _ in columns_X + columns_Y] + ["j_couple", "L"]
    headers = ["Etot/cm-1", *names, *(name + "'" for name in names), "Re(S)", "Im(S)"]

    def state_values(state: MolInnerState, columns: list[tuple[str, str]]) -> list[str]:
        return [_state_value(state, key) for _, key in columns]

    rows: list[list[str]] = []
    for energy_index in _energy_indices(energy_indices, result.Etot.size):
        indices = open_indices[energy_index]
        L_values = angular_momenta[energy_index]
        matrix = matrices[energy_index]
        for incoming, incoming_global in enumerate(indices):
            initial = basis[int(incoming_global)]
            if not matches(initial, initial_X, initial_Y, initial_j_couple):
                continue
            for outgoing, outgoing_global in enumerate(indices):
                final = basis[int(outgoing_global)]
                if not matches(final, final_X, final_Y, final_j_couple):
                    continue
                value = matrix[outgoing, incoming]
                rows.append(
                    [
                        f"{result.Etot[energy_index] * AU2CM:.8f}",
                        *state_values(initial.mis_X, columns_X),
                        *state_values(initial.mis_Y, columns_Y),
                        str(initial.j_couple),
                        _orbital_angular_momentum(float(L_values[incoming])),
                        *state_values(final.mis_X, columns_X),
                        *state_values(final.mis_Y, columns_Y),
                        str(final.j_couple),
                        _orbital_angular_momentum(float(L_values[outgoing])),
                        f"{value.real:.16E}",
                        f"{value.imag:.16E}",
                    ]
                )
    return _table(headers, rows)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def field_scan(scan: FieldScanResult) -> str:
    """Format a compact summary table for an electric or magnetic FieldScanResult."""
    magnetic = getattr(scan, "field_kind", "electric") == "magnetic"
    if magnetic:
        headers = ["index", "B_field/a.u.", "B_field/T", "B_field/G", "n_ch", "E_zero/a.u.", "inc_ch", "open_counts"]
    else:
        headers = ["index", "E_field/a.u.", "E_field/(kV/cm)", "n_ch", "E_zero/a.u.", "inc_ch", "open_counts"]
    rows: list[list[str]] = []
    for idx, point in enumerate(scan.points):
        open_counts = ",".join(str(mat.shape[0]) for mat in point.result.Smat)
        inc_label = "-" if point.incident_channel is None else str(point.incident_channel)
        if magnetic:
            rows.append(
                [
                    str(idx),
                    f"{point.strength_au:.6e}",
                    f"{magnetic_field_from_au(point.strength_au, 'T'):.6e}",
                    f"{magnetic_field_from_au(point.strength_au, 'G'):.6e}",
                    str(point.result.basis.n_channel),
                    f"{point.energy_zero:.10f}",
                    inc_label,
                    open_counts,
                ]
            )
        else:
            rows.append(
                [
                    str(idx),
                    f"{point.strength_au:.6e}",
                    f"{point.strength_au * AU2KVCM:.6f}",
                    str(point.result.basis.n_channel),
                    f"{point.energy_zero:.10f}",
                    inc_label,
                    open_counts,
                ]
            )
    header_line = (
        f"FieldScanResult: field_kind={getattr(scan, 'field_kind', 'electric')}, strengths={len(scan)}, mode={scan.energy_mode}, "
        f"bf_contractions={scan.bf_contractions}, peak_workspace={scan.peak_memory_mb:.2f} MiB"
        if magnetic
        else f"FieldScanResult: strengths={len(scan)}, mode={scan.energy_mode}, "
        f"bf_contractions={scan.bf_contractions}, peak_workspace={scan.peak_memory_mb:.2f} MiB"
    )
    return header_line + "\n" + _table(headers, rows)


AngularSelection: TypeAlias = float | Sequence[float] | None


def _angular_filter(values: AngularSelection, name: str) -> QuantumSelection:
    if values is None:
        return None
    items = (values,) if isinstance(values, (float, int)) else values
    return tuple(doubled(x, name, signed=name.startswith("m")) for x in items)


def smatrix(
    result: ScatteringResult | CoupledStatesResult | ReactiveScatteringResult | FieldScanResult,
    *,
    energy_indices: EnergySelection = None,
    t: QuantumSelection = None,
    t_prime: QuantumSelection = None,
    t_X: QuantumSelection = None,
    t_X_prime: QuantumSelection = None,
    state: QuantumSelection = None,
    v: QuantumSelection = None,
    j: QuantumSelection = None,
    state_prime: QuantumSelection = None,
    v_prime: QuantumSelection = None,
    j_prime: QuantumSelection = None,
    state_X: QuantumSelection = None,
    v_X: QuantumSelection = None,
    j_X: AngularSelection = None,
    state_Y: QuantumSelection = None,
    v_Y: QuantumSelection = None,
    j_Y: QuantumSelection = None,
    j_couple: QuantumSelection = None,
    state_X_prime: QuantumSelection = None,
    v_X_prime: QuantumSelection = None,
    j_X_prime: AngularSelection = None,
    state_Y_prime: QuantumSelection = None,
    v_Y_prime: QuantumSelection = None,
    j_Y_prime: QuantumSelection = None,
    j_couple_prime: QuantumSelection = None,
    m_X: AngularSelection = None,
    alpha_X: QuantumSelection = None,
    m_Y: AngularSelection = None,
    alpha_Y: QuantumSelection = None,
    l: QuantumSelection = None,  # noqa: E741 - l is the conventional end-over-end angular momentum.
    m_l: QuantumSelection = None,
    m_X_prime: AngularSelection = None,
    alpha_X_prime: QuantumSelection = None,
    m_Y_prime: AngularSelection = None,
    alpha_Y_prime: QuantumSelection = None,
    l_prime: QuantumSelection = None,
    m_l_prime: QuantumSelection = None,
    arrangement: QuantumSelection = None,
    K: QuantumSelection = None,
    arrangement_prime: QuantumSelection = None,
    K_prime: QuantumSelection = None,
    block_index: int | None = None,
) -> str:
    """
    Format selected S-matrix elements as a text table.

    Initial-state filters select matrix columns and final-state filters select
    matrix rows, following ``S[out, in]``. A filter may be one integer, a range,
    an integer sequence, or None to retain every available value. Atom-diatom,
    diatom-diatom, external-field, and Delves results use their corresponding
    filter families. The complex elements are written with 16 digits after the
    decimal point.

    Inputs:
        t, t_prime: QuantumSelection - incoming and outgoing A+BCD contracted levels
        t_X, t_X_prime: QuantumSelection - incoming and outgoing ABC+DE contracted levels on X
        result: ScatteringResult | CoupledStatesResult |
            ReactiveScatteringResult | FieldScanResult - completed scattering
            calculation
        energy_indices: EnergySelection - integer indices, slice, or integer
            sequence selecting total-energy entries; None selects all entries
        state, v, j: QuantumSelection - atom-diatom initial-state filters; v and
            j also label initial Delves channels
        state_prime, v_prime, j_prime: QuantumSelection - corresponding final-state
            filters
        state_X, v_X, j_X, state_Y, v_Y, j_Y, j_couple: QuantumSelection -
            diatom-diatom initial-state filters
        state_X_prime, v_X_prime, j_X_prime, state_Y_prime, v_Y_prime,
            j_Y_prime, j_couple_prime: QuantumSelection - diatom-diatom
            final-state filters
        j_X, m_X, alpha_X, m_Y, alpha_Y, l, m_l: QuantumSelection -
            external-field initial-channel filters (j_X applies to A+BC_electric without atomic nuclear spin)
        j_X_prime, m_X_prime, alpha_X_prime, m_Y_prime,
            alpha_Y_prime, l_prime, m_l_prime: QuantumSelection - external-field
            final-channel filters
        arrangement, K: QuantumSelection - Delves initial-channel filters
        arrangement_prime, K_prime: QuantumSelection - Delves final-channel filters
        block_index: int | None - coupled-states K-block result to report; may be
            omitted only when the result contains one block

    Returns:
        output: str - formatted S-matrix table with total energies in cm-1
    """
    # Only a triatom uses t. Keep the public v and t filters disjoint.
    scalar = isinstance(result, (ScatteringResult, CoupledStatesResult)) and isinstance(result.basis, ChannelBasis)
    tri_X = scalar and any(c.mis_X.t is not None for c in result.basis)
    tri_Y = scalar and any(c.mis_Y.t is not None for c in result.basis)
    if tri_X:
        _reject_filters("ABC+DE", (("v_X", v_X), ("v_X_prime", v_X_prime)))
        v_X, v_X_prime = t_X, t_X_prime
    else:
        _reject_filters("systems without a triatomic X", (("t_X", t_X), ("t_X_prime", t_X_prime)))
    if tri_Y:
        _reject_filters("A+BCD", (("v", v), ("v_prime", v_prime)))
        v, v_prime = t, t_prime
    else:
        _reject_filters("systems without a triatomic Y", (("t", t), ("t_prime", t_prime)))

    diatom_filters = (
        ("state_X", state_X),
        ("v_X", v_X),
        ("j_X", j_X),
        ("state_Y", state_Y),
        ("v_Y", v_Y),
        ("j_Y", j_Y),
        ("j_couple", j_couple),
        ("state_X_prime", state_X_prime),
        ("v_X_prime", v_X_prime),
        ("j_X_prime", j_X_prime),
        ("state_Y_prime", state_Y_prime),
        ("v_Y_prime", v_Y_prime),
        ("j_Y_prime", j_Y_prime),
        ("j_couple_prime", j_couple_prime),
    )
    electric_filters = (
        ("m_X", m_X),
        ("alpha_X", alpha_X),
        ("m_Y", m_Y),
        ("alpha_Y", alpha_Y),
        ("l", l),
        ("m_l", m_l),
        ("m_X_prime", m_X_prime),
        ("alpha_X_prime", alpha_X_prime),
        ("m_Y_prime", m_Y_prime),
        ("alpha_Y_prime", alpha_Y_prime),
        ("l_prime", l_prime),
        ("m_l_prime", m_l_prime),
    )
    delves_filters = (("arrangement", arrangement), ("K", K), ("arrangement_prime", arrangement_prime), ("K_prime", K_prime))

    from pyticc.scattering.scan import FieldScanResult

    if isinstance(result, FieldScanResult):
        _reject_filters(
            "field-scan",
            (
                ("state", state),
                ("v", v),
                ("j", j),
                ("state_prime", state_prime),
                ("v_prime", v_prime),
                ("j_prime", j_prime),
                *diatom_filters,
                *electric_filters,
                *delves_filters,
                ("block_index", block_index),
            ),
        )
        blocks_out: list[str] = [field_scan(result)]
        for idx, point in enumerate(result.points):
            if isinstance(point.result.basis, MagneticChannelBasis):
                label = f"B={magnetic_field_from_au(point.strength_au, 'T'):.6e} T ({point.strength_au:.6e} a.u.)"
                header = f"\n--- Field [{idx}] {label} ---"
                blocks_out.append(header + "\n" + _smatrix_fs_magnetic(point.result, energy_indices))
            else:
                header = f"\n--- Field [{idx}] E={point.strength_au:.6e} a.u. ({point.strength_au * AU2KVCM:.6f} kV/cm) ---"
                blocks_out.append(header + "\n" + _smatrix_fs_electric(point.result, energy_indices))
        return "\n".join(blocks_out)

    if isinstance(result, ScatteringResult) and isinstance(result.basis, MagneticChannelBasis):
        _reject_filters(
            "magnetic-field",
            (
                ("state", state),
                ("v", v),
                ("j", j),
                ("state_prime", state_prime),
                ("v_prime", v_prime),
                ("j_prime", j_prime),
                *diatom_filters,
                *delves_filters,
                ("block_index", block_index),
            ),
        )
        return _smatrix_fs_magnetic(
            result,
            energy_indices,
            two_m_X=_angular_filter(m_X, "m_X"),
            alpha_X=alpha_X,
            two_m_Y=_angular_filter(m_Y, "m_Y"),
            alpha_Y=alpha_Y,
            l=l,
            m_l=m_l,
            two_m_X_prime=_angular_filter(m_X_prime, "m_X_prime"),
            alpha_X_prime=alpha_X_prime,
            two_m_Y_prime=_angular_filter(m_Y_prime, "m_Y_prime"),
            alpha_Y_prime=alpha_Y_prime,
            l_prime=l_prime,
            m_l_prime=m_l_prime,
        )

    if isinstance(result, ScatteringResult) and isinstance(result.basis, ElectricChannelBasis):
        is_atom_diatom = result.basis.is_atom_diatom
        context = "A+BC_electric" if is_atom_diatom else "AB+CD_electric"
        disallowed_electric = (
            () if is_atom_diatom and not result.basis.monomer_X.monomer.has_nuclear_spin else (("j_X", j_X), ("j_X_prime", j_X_prime))
        )
        _reject_filters(
            context,
            (
                ("state", state),
                ("v", v),
                ("j", j),
                ("state_prime", state_prime),
                ("v_prime", v_prime),
                ("j_prime", j_prime),
                *(item for item in diatom_filters if item[0] not in ("j_X", "j_X_prime")),
                *disallowed_electric,
                *delves_filters,
                ("block_index", block_index),
            ),
        )
        return _smatrix_fs_electric(
            result,
            energy_indices,
            two_j_X=_angular_filter(j_X, "j_X"),
            two_m_X=_angular_filter(m_X, "m_X"),
            alpha_X=alpha_X,
            two_m_Y=_angular_filter(m_Y, "m_Y"),
            alpha_Y=alpha_Y,
            l=l,
            m_l=m_l,
            two_j_X_prime=_angular_filter(j_X_prime, "j_X_prime"),
            two_m_X_prime=_angular_filter(m_X_prime, "m_X_prime"),
            alpha_X_prime=alpha_X_prime,
            two_m_Y_prime=_angular_filter(m_Y_prime, "m_Y_prime"),
            alpha_Y_prime=alpha_Y_prime,
            l_prime=l_prime,
            m_l_prime=m_l_prime,
        )

    if isinstance(result, ReactiveScatteringResult):
        _reject_filters(
            "Delves",
            (("state", state), ("state_prime", state_prime), *diatom_filters, *electric_filters, ("block_index", block_index)),
        )
        return _smatrix_delves(
            result,
            energy_indices,
            arrangement=arrangement,
            v=v,
            j=j,
            K=K,
            arrangement_prime=arrangement_prime,
            v_prime=v_prime,
            j_prime=j_prime,
            K_prime=K_prime,
        )

    if isinstance(result.basis, SpinChannelBasis):
        _reject_filters(
            "spin-resolved",
            (
                ("state", state),
                ("v", v),
                ("j", j),
                ("state_prime", state_prime),
                ("v_prime", v_prime),
                ("j_prime", j_prime),
                *diatom_filters,
                *electric_filters,
                *delves_filters,
            ),
        )
        return _smatrix_spin(result, energy_indices, block_index)

    _reject_filters("field-free", (*electric_filters, *delves_filters))
    basis = cast(ChannelBasis, result.basis)
    active_X = any(not _is_atom_state(channel.mis_X) for channel in basis)
    active_Y = any(not _is_atom_state(channel.mis_Y) for channel in basis)
    if active_X and active_Y or basis.molecule_exchange:
        _reject_filters(
            "diatom-diatom",
            (("state", state), ("v", v), ("j", j), ("state_prime", state_prime), ("v_prime", v_prime), ("j_prime", j_prime)),
        )
        output = _smatrix_diatom_diatom(
            result,
            energy_indices,
            state_X=state_X,
            v_X=v_X,
            j_X=j_X,
            state_Y=state_Y,
            v_Y=v_Y,
            j_Y=j_Y,
            j_couple=j_couple,
            state_X_prime=state_X_prime,
            v_X_prime=v_X_prime,
            j_X_prime=j_X_prime,
            state_Y_prime=state_Y_prime,
            v_Y_prime=v_Y_prime,
            j_Y_prime=j_Y_prime,
            j_couple_prime=j_couple_prime,
            block_index=block_index,
        )
        if basis.molecule_exchange:
            return f"molecule_exchange={basis.molecule_exchange:+d}; X/Y label canonical state pairs\n" + output
        return output

    _reject_filters("atom-diatom", diatom_filters)
    return _smatrix_atom_diatom(
        result,
        energy_indices,
        state=state,
        v=v,
        j=j,
        state_prime=state_prime,
        v_prime=v_prime,
        j_prime=j_prime,
        block_index=block_index,
    )
