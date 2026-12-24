"""Compact views of coupled singlet channels for scalar PES contractions."""

from dataclasses import replace

from pyticc.basis.channel import Channel, ChannelBasis, ExchangeAdaptation
from pyticc.basis.monomer import AtomSpec, DiatomBasis
from pyticc.spin.channel import SpinChannel, SpinChannelBasis
from pyticc.spin.diatom import DiatomFSBasis
from pyticc.spin.monomer import Monomer
from pyticc.system import ChannelSpec, MolInnerState, ScatteringType, ScattSystem


def _compact(monomer: Monomer) -> AtomSpec | DiatomBasis | None:
    if monomer.has_nuclear_spin or monomer.two_S:
        return None
    if isinstance(monomer.fs, DiatomFSBasis):
        if monomer.fs.rovib is None:
            return None
        retained = frozenset((b.v, b.two_f // 2) for b in monomer.blocks if b.v is not None)
        return DiatomBasis(monomer.rovib, monomer.energy_zero, retained)
    block = monomer.blocks[0]
    if monomer.two_L == 0 and block.parity == 1 and block.energies[0] == monomer.energy_zero:
        return AtomSpec()
    return None


def _states(monomer: Monomer) -> tuple[MolInnerState, ...]:
    return tuple(MolInnerState(j=b.two_f // 2, v=b.v, Eint=float(b.energies[0] - monomer.energy_zero)) for b in monomer.blocks)


def compact_system(system: ScattSystem, basis: SpinChannelBasis, selection: ChannelSpec) -> ScattSystem | None:
    """Pack numerical singlets for the scalar kernels without recoupling or reordering.

    Inputs:
        system: field-free system with a scalar potential
        basis: coupled channels including symmetry and energy selections
        selection: channel limits used to construct the basis

    Returns:
        A scalar system sharing the radial arrays and exchange coefficients,
        or None when a general spin contraction is required.
    """
    x = _compact(basis.monomer_X)
    y = x if basis.monomer_Y is basis.monomer_X else _compact(basis.monomer_Y)
    if x is None or not isinstance(y, DiatomBasis):
        return None
    if basis.two_J % 2:
        raise ValueError("Spin-free scalar channels require integer Jtot")
    left, right = _states(basis.monomer_X), _states(basis.monomer_Y)

    def pack(c: SpinChannel) -> Channel:
        return Channel(left[c.block_X], right[c.block_Y], c.two_fXY // 2, c.two_K // 2, c.E_int)

    exchange = None
    if (ex := basis.exchange) is not None:
        exchange = ExchangeAdaptation(ex.eta, tuple(map(pack, ex.source_channels)), ex.source_indices, ex.coefficients)
    compact = ChannelBasis(tuple(map(pack, basis)), basis.two_J // 2, basis.system_parity, selection, exchange)
    kind = ScatteringType.ATOM_DIATOM if isinstance(x, AtomSpec) else ScatteringType.DIATOM_DIATOM
    return replace(system, monomer_X=x, monomer_Y=y, scattering_type=kind, basis=compact, Jtot=compact.Jtot)
