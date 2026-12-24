"""Channel and level tables for the public report module."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np

from pyticc.basis.channel import ChannelBasis
from pyticc.basis.kblock import KBlock
from pyticc.basis.monomer import DiabaticDiatom, DiatomBasis
from pyticc.basis.triatom import Triatom
from pyticc.constants import AU2CM, AU2KVCM, magnetic_field_from_au
from pyticc.energy import EnergyInput, get_Etot
from pyticc.match.delves import DelvesAsymptoticBasis
from pyticc.result import KBlockResult
from pyticc.spin import ElectricChannelBasis, MagneticChannelBasis, Monomer, SpinChannelBasis
from pyticc.system import MolInnerState

ReportBasis: TypeAlias = ChannelBasis | SpinChannelBasis | ElectricChannelBasis | MagneticChannelBasis | DelvesAsymptoticBasis


# ----------------------------------------------------------------------------------------
def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    header = "  ".join(value.rjust(width) for value, width in zip(headers, widths, strict=True))
    separator = "  ".join("-" * width for width in widths)
    body = ["  ".join(value.rjust(width) for value, width in zip(row, widths, strict=True)) for row in rows]
    return "\n".join((header, separator, *body))


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def rovib_levels(basis: Monomer | DiatomBasis | DiabaticDiatom | Triatom) -> str:
    """
    Format the retained monomer levels as a text table.

    Electronic-state labels are included for a diabatic basis. Levels are
    sorted by internal energy, and energies are converted to cm-1.

    Inputs:
        basis: Monomer | DiatomBasis | DiabaticDiatom | Triatom - monomer to report

    Returns:
        output: str - formatted rovibrational-level table
    """
    if isinstance(basis, Monomer):
        if basis.is_atom or basis.has_nuclear_spin or getattr(basis.fs, "rovib", None) is None:
            return spin_levels(basis)
        states = sorted(
            (MolInnerState(j=b.two_f // 2, v=b.v, Eint=float(b.energies[0] - basis.energy_zero)) for b in basis.blocks), key=lambda state: state.Eint
        )
    else:
        states = sorted(basis.mis_iter(float("inf")), key=lambda state: state.Eint)
    columns = _state_columns(states)
    headers = [name for name, _ in columns] + ["E_int/cm-1"]
    rows = [[*(_state_value(state, key) for _, key in columns), f"{state.Eint * AU2CM:.6f}"] for state in states]
    return _table(headers, rows)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def spin_levels(basis: Monomer) -> str:
    """Format retained atomic or diatomic fine/hyperfine monomer levels."""
    ang = "f" if basis.has_nuclear_spin else "j"
    fmt = ".12f" if basis.has_nuclear_spin else ".8f"
    rows = []
    for block in basis.blocks:
        for tau, rel in enumerate(block.relative_energies):
            energy = (block.reference_energy - basis.energy_zero) + float(rel)
            row = [str(block.v)] if basis.is_diatom else []
            row.extend([str(block.two_f / 2), str(tau), str(block.parity), f"{energy * AU2CM:{fmt}}"])
            rows.append(row)
    headers = ("v", ang, "tau", "epsilon", "E_int/cm-1") if basis.is_diatom else (ang, "tau", "epsilon", "E_int/cm-1")
    return _table(headers, rows)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _fs_electric_atom_two_j(basis: ElectricChannelBasis, channel) -> int:
    level = basis.level_X(channel)
    return int(basis.monomer_X.monomer.blocks[level.block].two_f)


def _fs_electric_notes(basis: ElectricChannelBasis) -> list[str]:
    notes = [
        f"electric_strength={basis.electric_strength:.6e} a.u. ({basis.electric_strength * AU2KVCM:.6f} kV/cm), "
        f"M={basis.M:g}, energy_zero={basis.energy_zero:.10f} a.u."
    ]
    if basis.molecule_exchange:
        notes.append(f"molecule_exchange={basis.molecule_exchange:+d}; X/Y label canonical state pairs")
    if basis.reflection_symmetry:
        notes.append(f"reflection_symmetry={basis.reflection_symmetry:+d}; M=0 eigenchannels, signed projections are representative labels")
    return notes


def _fs_magnetic_notes(basis: MagneticChannelBasis) -> list[str]:
    strength = basis.magnetic_strength
    notes = [
        f"magnetic_strength={strength:.6e} a.u. ({magnetic_field_from_au(strength, 'T'):.6e} T, "
        f"{magnetic_field_from_au(strength, 'G'):.6e} G), "
        f"M={basis.M:g}, P={basis.system_parity:+d}, energy_zero={basis.energy_zero:.10f} a.u."
    ]
    if basis.molecule_exchange:
        notes.append(f"molecule_exchange={basis.molecule_exchange:+d}; X/Y label canonical state pairs")
    return notes


def _is_atom_state(state: MolInnerState) -> bool:
    return state.v is None and state.t is None and state.electronic_state is None and state.j == 0


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _state_columns(states: Sequence[MolInnerState], suffix: str = "") -> list[tuple[str, str]]:
    columns: list[tuple[str, str]] = []
    if any(state.electronic_state is not None for state in states):
        columns.append((f"state{suffix}", "electronic_state"))
    if any(state.v is not None for state in states):
        columns.append((f"v{suffix}", "v"))
    if any(state.t is not None for state in states):
        columns.append((f"t{suffix}", "t"))
    columns.append((f"j{suffix}", "j"))
    return columns


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def _state_value(state: MolInnerState, attribute: str) -> str:
    value = getattr(state, attribute)
    return "-" if value is None else str(value)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def channels(basis: ReportBasis) -> str:
    """
    Format the channel quantum numbers and internal energies as a text table.

    Only quantum numbers belonging to active monomers are included. Electronic
    states are shown when present, while Jtot and parity are omitted.

    Inputs:
        basis: ReportBasis - channel basis to report

    Returns:
        output: str - formatted channel table with energies in cm-1
    """
    if isinstance(basis, DelvesAsymptoticBasis):
        rows = [
            [
                str(index),
                str(arrangement),
                str(v),
                str(j),
                str(K),
                f"{energy * AU2CM:.6f}",
            ]
            for index, ((arrangement, v, j, K), energy) in enumerate(zip(basis.qns, basis.energies, strict=True), start=1)
        ]
        return _table(("n", "a", "v", "j", "K", "E_int/cm-1"), rows)

    if isinstance(basis, ElectricChannelBasis):
        show_atom_j = basis.monomer_X.is_identity_expansion and not basis.monomer_X.monomer.has_nuclear_spin
        rows = [
            [
                str(index),
                f"{_fs_electric_atom_two_j(basis, channel) / 2:g}" if show_atom_j else str(channel.alpha_X),
                f"{channel.m_X:g}",
                str(channel.alpha_Y),
                f"{channel.m_Y:g}",
                str(channel.l),
                str(channel.m_l),
                f"{channel.E_int * AU2CM:.6f}",
            ]
            for index, channel in enumerate(basis, start=1)
        ]
        headers = (
            ("n", "j_X", "m_X", "alpha_Y", "m_Y", "l", "m_l", "E_int/cm-1")
            if show_atom_j
            else ("n", "alpha_X", "m_X", "alpha_Y", "m_Y", "l", "m_l", "E_int/cm-1")
        )
        prefix = "\n".join(_fs_electric_notes(basis)) + "\n"
        return prefix + _table(headers, rows)

    if isinstance(basis, MagneticChannelBasis):
        rows = [
            [
                str(index),
                f"{channel.m_X:g}",
                str(channel.parity_X),
                str(channel.alpha_X),
                f"{channel.m_Y:g}",
                str(channel.parity_Y),
                str(channel.alpha_Y),
                str(channel.l),
                str(channel.m_l),
                f"{channel.E_int * AU2CM:.6f}",
            ]
            for index, channel in enumerate(basis, start=1)
        ]
        headers = ("n", "m_X", "eps_X", "alpha_X", "m_Y", "eps_Y", "alpha_Y", "l", "m_l", "E_int/cm-1")
        prefix = "\n".join(_fs_magnetic_notes(basis)) + "\n"
        return prefix + _table(headers, rows)

    if isinstance(basis, SpinChannelBasis):
        has_nuc = basis.monomer_X.has_nuclear_spin or basis.monomer_Y.has_nuclear_spin
        ang = "f" if has_nuc else "j"
        fmt = ".12f" if has_nuc else ".6f"
        headers: list[str] = ["n"]
        if basis.monomer_X.is_diatom:
            headers.append("v_X")
        headers.extend([f"{ang}_X", "tau_X", "epsilon_X"])
        if basis.monomer_Y.is_diatom:
            headers.append("v_Y")
        headers.extend([f"{ang}_Y", "tau_Y", "epsilon_Y", f"{ang}_XY", "K", "E_int/cm-1"])
        rows = []
        for index, channel in enumerate(basis, start=1):
            bx = basis.monomer_X.blocks[channel.block_X]
            by = basis.monomer_Y.blocks[channel.block_Y]
            row = [str(index)]
            if basis.monomer_X.is_diatom:
                row.append(str(bx.v))
            row.extend([str(bx.two_f / 2), str(channel.tau_X), str(bx.parity)])
            if basis.monomer_Y.is_diatom:
                row.append(str(by.v))
            row.extend(
                [str(by.two_f / 2), str(channel.tau_Y), str(by.parity), str(channel.two_fXY / 2), str(channel.K), f"{channel.E_int * AU2CM:{fmt}}"]
            )
            rows.append(row)
        label = f"molecule_exchange={basis.molecule_exchange:+d}; X/Y label canonical state pairs\n" if basis.molecule_exchange else ""
        return label + _table(headers, rows)

    exchange_label = f"molecule_exchange={basis.molecule_exchange:+d}; X/Y label canonical state pairs\n" if basis.molecule_exchange else ""
    if basis.n_channel == 0:
        return exchange_label + _table(("n", "K", "E_int/cm-1"), ())

    states_X = [channel.mis_X for channel in basis]
    states_Y = [channel.mis_Y for channel in basis]
    active_X = not all(_is_atom_state(state) for state in states_X)
    active_Y = not all(_is_atom_state(state) for state in states_Y)
    columns: list[tuple[str, str, str]] = []

    if active_X and active_Y:
        columns.extend((header, "X", attribute) for header, attribute in _state_columns(states_X, "_X"))
        columns.extend((header, "Y", attribute) for header, attribute in _state_columns(states_Y, "_Y"))
        include_coupled_j = True
    else:
        side = "X" if active_X else "Y"
        states = states_X if active_X else states_Y
        columns.extend((header, side, attribute) for header, attribute in _state_columns(states))
        include_coupled_j = any(channel.j_couple != (channel.mis_X.j if active_X else channel.mis_Y.j) for channel in basis)

    headers = ["n", *(header for header, _, _ in columns)]
    if include_coupled_j:
        headers.append("j_couple")
    headers.extend(("K", "E_int/cm-1"))

    rows: list[list[str]] = []
    for index, channel in enumerate(basis, start=1):
        row = [str(index)]
        for _, side, attribute in columns:
            state = channel.mis_X if side == "X" else channel.mis_Y
            row.append(_state_value(state, attribute))
        if include_coupled_j:
            row.append(str(channel.j_couple))
        row.extend((str(channel.K), f"{channel.E_int * AU2CM:.6f}"))
        rows.append(row)
    return exchange_label + _table(headers, rows)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def open_closed(basis: ReportBasis, energies: EnergyInput) -> str:
    """
    Format open and closed channel counts at each total energy.

    Inputs:
        basis: ReportBasis - channel basis used to classify thresholds
        energies: EnergyInput - total energies in atomic units, or a path to a
            one-column energy file

    Returns:
        output: str - formatted channel-count table with energies in cm-1
    """
    values = get_Etot(energies)
    if isinstance(basis, DelvesAsymptoticBasis):
        open_mask = basis.energies[np.newaxis, :] < values[:, np.newaxis]
        n_open = np.sum(open_mask, axis=1)
        n_closed = basis.n_channel - n_open
    else:
        counts = basis.open_closed(values)
        n_open = counts.n_open
        n_closed = counts.n_closed
    rows = [
        [str(index), f"{energy * AU2CM:.8f}", str(n_open_value), str(n_closed_value)]
        for index, (energy, n_open_value, n_closed_value) in enumerate(
            zip(values, n_open, n_closed, strict=True),
            start=1,
        )
    ]
    return _table(("n", "Etot/cm-1", "open", "closed"), rows)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def k_blocks(blocks: Sequence[KBlock | KBlockResult]) -> str:
    """
    Format CS or NNCC K-block membership and ownership information.

    Inputs:
        blocks: Sequence[KBlock | KBlockResult] - K blocks or completed block
            results to report

    Returns:
        output: str - formatted K-block table
    """
    values = [item.block if isinstance(item, KBlockResult) else item for item in blocks]
    rows = [
        [
            str(block.index),
            str(block.center_K),
            ",".join(str(value) for value in block.K_values),
            str(len(block.channel_indices)),
            ",".join(str(value) for value in block.owned_K_values),
            str(len(block.owned_channel_indices)),
        ]
        for block in values
    ]
    return _table(("block", "center_K", "K_values", "channels", "owned_K", "owned_channels"), rows)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
