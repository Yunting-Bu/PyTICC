"""Parity-adapted 2+2 channels formed from hyperfine monomer eigenlevels."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from numbers import Integral
from typing import overload

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.basis.channel import OpenClosedChannels
from pyticc.energy import EnergyInput, get_Etot
from pyticc.hyperfine_structure.monomer import HFSMonomerBasis


@dataclass(frozen=True)
class HFSDiatomDiatomChannel:
    r"""
    One normalized parity-adapted BF channel of two hyperfine diatoms.

    Formula:
        c=(a_X,a_Y,f12,K;J,P), a_i=(v_i,f_i,tau_i,epsilon_i),
        f_X+f_Y->f12, f12+l->J.
        The enclosing basis supplies J,P and the monomer eigenlevels. j and
        I remain components of each monomer eigenvector, rather than extra
        channel labels. M is degenerate in zero field and is not enumerated.

    Members:
        block_X, block_Y: int - fixed-(v,f,epsilon) monomer block indices
        tau_X, tau_Y: int - hyperfine eigenlevel columns in those blocks
        two_f12: int - twice coupled monomer total angular momentum f12
        two_K: int - twice nonnegative BF projection along z parallel to R
        E_int: float - summed threshold relative to the two common monomer
            zeros, Hartree
    """

    block_X: int
    tau_X: int
    block_Y: int
    tau_Y: int
    two_f12: int
    two_K: int
    E_int: float

    @property
    def K(self) -> float:
        """Return the physical BF projection K, in units of hbar."""
        return self.two_K / 2.0


@dataclass(frozen=True)
class HFSExchangeAdaptation:
    r"""
    Sparse expansion of complete-molecule exchange eigenchannels.

    Formula:
        For normalized labeled BF channels, exchange sends c=(a,b,f12,K)
        to s_c bar(c), where bar(c)=(b,a,f12,K) and
        s_c=P epsilon_a epsilon_b (-1)^(f_a+f_b-f12).
        This is the SF exchange phase (-1)^(f_a+f_b-f12+l), using
        P=epsilon_a epsilon_b (-1)^l. Retain a<=b and
        |c;eta>=[|c>+eta s_c|bar(c)>]/sqrt[2(1+delta_ab)].
        For a=b retain eta s_c=1, with unit coefficient.
        T[source_indices[i,k],i]+=coefficients[i,k], k=0,1, so T.T T=I.
        Internal identical-nucleus statistics were already applied in each
        monomer. No further nuclear statistical weights are inserted here.

    Members:
        eta: int - requested whole-molecule exchange eigenvalue, +/-1
        source_channels: tuple - exchange-closed labeled BF channels
        source_indices: NDArray[np.int64] - source rows, shape (n_adapted,2)
        coefficients: NDArray[np.float64] - real dimensionless coefficients,
            same shape; the second coefficient is zero for a=b
        permutation: NDArray[np.int64] - exchanged source row, (n_source,)
        phases: NDArray[np.float64] - s_c in source order, (n_source,)
    """

    eta: int
    source_channels: tuple[HFSDiatomDiatomChannel, ...]
    source_indices: NDArray[np.int64]
    coefficients: NDArray[np.float64]
    permutation: NDArray[np.int64]
    phases: NDArray[np.float64]


@dataclass(frozen=True)
class HFSDiatomDiatomBasis(Sequence[HFSDiatomDiatomChannel]):
    """
    Two-hyperfine-diatom BF channel basis for one conserved (J,P) block.

    Members:
        channels: tuple[HFSDiatomDiatomChannel,...] - increasing-threshold order
        monomer_X, monomer_Y: HFSMonomerBasis - retained monomer eigensystems
        two_J: int - twice conserved collision total angular momentum J
        system_parity: int - conserved total spatial parity P, +/-1
        exchange: HFSExchangeAdaptation | None - optional complete-molecule
            exchange expansion; channels then label canonical state pairs
    """

    channels: tuple[HFSDiatomDiatomChannel, ...]
    monomer_X: HFSMonomerBasis
    monomer_Y: HFSMonomerBasis
    two_J: int
    system_parity: int
    exchange: HFSExchangeAdaptation | None = None

    @property
    def n_channel(self) -> int:
        """Return the number of channels in this (J,P) block."""
        return len(self.channels)

    @property
    def Jtot(self) -> float:
        """Return the physical conserved collision angular momentum J."""
        return self.two_J / 2.0

    @property
    def molecule_exchange(self) -> int:
        """Return the whole-molecule exchange eigenvalue, or zero if unused."""
        return 0 if self.exchange is None else self.exchange.eta

    @property
    def E_int(self) -> NDArray[np.float64]:
        """Return common-zero thresholds in Hartree, shape (n_channel,)."""
        return np.asarray([channel.E_int for channel in self.channels], dtype=np.float64)

    def open_closed(self, total_energies: EnergyInput) -> OpenClosedChannels:
        """
        Classify channels using the shared total-energy reference.

        Inputs:
            total_energies: EnergyInput - total energies in Hartree, shape
                (n_energy,), or a one-column atomic-unit energy file

        Returns:
            result: OpenClosedChannels - open iff E_total>E_int, mask shape
                (n_energy,n_channel); exact-threshold channels are closed
        """
        energies = get_Etot(total_energies)
        return OpenClosedChannels(self.E_int[np.newaxis, :] < energies[:, np.newaxis])

    def signed_K_components(self, index: int) -> tuple[tuple[int, float], ...]:
        r"""
        Return the normalized signed-K expansion for one parity channel.

        Formula:
            |c;K,JMP>=[|c;K,JM>+s_c|c;-K,JM>]/sqrt[2(1+delta_K0)],
            s_c=P epsilon_X epsilon_Y (-1)^(f12-J).
            K=0 survives only for s_c=1 and has coefficient one. For K>0
            the two coefficients are (1,s_c)/sqrt(2). Signed BF states are
            orthonormal and use the project's normalized Wigner rotations.
            If molecule exchange is selected, this K expansion acts on the
            canonical exchange eigenstates; the two adaptations commute.

        Inputs:
            index: int - channel position in the enclosing basis

        Returns:
            components: tuple[(int,float),...] - (twice signed K, real
                dimensionless coefficient), with positive K first
        """
        channel = self.channels[index]
        if channel.two_K == 0:
            return ((0, 1.0),)
        epsilon = self.monomer_X.blocks[channel.block_X].parity * self.monomer_Y.blocks[channel.block_Y].parity
        phase = self.system_parity * epsilon * (-1) ** ((channel.two_f12 - self.two_J) // 2)
        return ((channel.two_K, 1.0 / np.sqrt(2.0)), (-channel.two_K, phase / np.sqrt(2.0)))

    def __len__(self) -> int:
        return self.n_channel

    @overload
    def __getitem__(self, index: int) -> HFSDiatomDiatomChannel: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[HFSDiatomDiatomChannel, ...]: ...

    def __getitem__(self, index: int | slice) -> HFSDiatomDiatomChannel | tuple[HFSDiatomDiatomChannel, ...]:
        return self.channels[index]


def _integer(value: int, name: str, *, allowed: tuple[int, ...] | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if (allowed is None and result < 0) or (allowed is not None and result not in allowed):
        raise ValueError(f"Invalid {name}: {result}")
    return result


def _levels(monomer: HFSMonomerBasis, cutoff: float) -> tuple[tuple[int, int, float], ...]:
    levels = []
    if not np.isfinite(monomer.energy_zero):
        raise ValueError("Monomer energy zeros must be finite")
    for index, block in enumerate(monomer.blocks):
        for tau, relative in enumerate(block.relative_energies):
            energy = float((block.reference_energy - monomer.energy_zero) + relative)
            if not np.isfinite(energy):
                raise ValueError("Hyperfine channel thresholds must be finite")
            if energy <= cutoff:
                levels.append((index, tau, energy))
    return tuple(levels)


def adapt_hfs_molecule_exchange(basis: HFSDiatomDiatomBasis, eta: int) -> HFSDiatomDiatomBasis:
    r"""
    Select normalized whole-molecule exchange eigenchannels.

    Formula:
        Use the phase and expansion defined by HFSExchangeAdaptation.
        Canonical ordering is lexicographic in (block,tau), which preserves
        distinct eigenvectors even at exact energy degeneracy.

    Inputs:
        basis: HFSDiatomDiatomBasis - exchange-closed labeled BF channels;
            both monomers must reference the same HFSMonomerBasis object
        eta: int - whole-molecule exchange eigenvalue +/-1

    Returns:
        adapted: HFSDiatomDiatomBasis - canonical channels and their sparse
            orthonormal source expansion; a forbidden block can be empty
    """
    eta = _integer(eta, "molecule exchange eigenvalue", allowed=(-1, 1))
    if basis.exchange is not None:
        raise ValueError("Channel basis is already molecule-exchange adapted")
    if basis.monomer_X is not basis.monomer_Y:
        raise ValueError("Molecule exchange requires the same HFS monomer object for X and Y")
    source = tuple(basis)
    lookup = {(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_f12, c.two_K): i for i, c in enumerate(source)}
    if len(lookup) != len(source):
        raise ValueError("Exchange source channels must be unique")
    retained, positions, weights = [], [], []
    permutation = np.empty(len(source), dtype=np.int64)
    phases = np.empty(len(source), dtype=np.float64)
    for i, channel in enumerate(source):
        c = channel
        partner = lookup.get((c.block_Y, c.tau_Y, c.block_X, c.tau_X, c.two_f12, c.two_K))
        if partner is None:
            raise ValueError("Molecule exchange requires a channel basis closed under X/Y exchange")
        left, right = basis.monomer_X.blocks[c.block_X], basis.monomer_Y.blocks[c.block_Y]
        phase = basis.system_parity * left.parity * right.parity * (-1) ** ((left.two_f + right.two_f - c.two_f12) // 2)
        permutation[i], phases[i] = partner, phase
        a, b = (c.block_X, c.tau_X), (c.block_Y, c.tau_Y)
        if a > b or (a == b and eta * phase != 1):
            continue
        retained.append(c)
        positions.append((i, partner))
        weights.append((1.0, 0.0) if a == b else (1.0 / np.sqrt(2.0), eta * phase / np.sqrt(2.0)))
    source_indices = np.asarray(positions, dtype=np.int64).reshape(-1, 2)
    coefficients = np.asarray(weights, dtype=np.float64).reshape(-1, 2)
    for array in (source_indices, coefficients, permutation, phases):
        array.setflags(write=False)
    exchange = HFSExchangeAdaptation(eta, source, source_indices, coefficients, permutation, phases)
    return replace(basis, channels=tuple(retained), exchange=exchange)


def build_hfs_diatom_diatom_channels(
    monomer_X: HFSMonomerBasis,
    monomer_Y: HFSMonomerBasis,
    two_J: int,
    system_parity: int,
    *,
    E_X_cut: float = np.inf,
    E_Y_cut: float = np.inf,
    two_K_cut: int | None = None,
    molecule_exchange: int = 0,
) -> HFSDiatomDiatomBasis:
    r"""
    Build a normalized parity-adapted BF 2+2 hyperfine channel basis.

    Formula:
        |f_X-f_Y|<=f12<=f_X+f_Y, with unit steps; f12+l->J and integer l
        require (2*f12) mod 2=(2*J) mod 2.
        K=0,1,... or K=1/2,3/2,..., with 0<=K<=min(J,f12).
        At K=0 retain P epsilon_X epsilon_Y (-1)^(f12-J)=1.
        For K>0 use the normalized expansion in signed_K_components.
        The equivalent SF channels have |J-f12|<=l<=J+f12 and
        P=epsilon_X epsilon_Y (-1)^l. No M or monomer m_f degeneracy is
        enumerated; angular momenta are dimensionless in units of hbar.

        E_int=[(E_ref,X-E_zero,X)+e_rel,X,tau_X]
             +[(E_ref,Y-E_zero,Y)+e_rel,Y,tau_Y].
        This evaluates small shifts before adding a large absolute reference.
        The same physical monomer zeros are used for every J,P,f and I sector.

    Inputs:
        monomer_X, monomer_Y: HFSMonomerBasis - hyperfine eigenstates, including
            existing internal identical-nucleus statistical selections
        two_J: int - nonnegative twice collision total angular momentum J
        system_parity: int - total spatial parity P, -1 or +1
        E_X_cut, E_Y_cut: float - inclusive monomer threshold cutoffs in
            Hartree relative to their common zeros; +/-inf are permitted
        two_K_cut: int | None - nonnegative upper bound on twice K; None
            retains the full allowed K space
        molecule_exchange: int - 0 keeps labeled monomers; +/-1 selects
            HFSExchangeAdaptation and requires identical retained state sets

    Returns:
        basis: HFSDiatomDiatomBasis - channels sorted by threshold, then
            (block_X,tau_X,block_Y,tau_Y,two_f12,two_K); can be empty
    """
    if not isinstance(monomer_X, HFSMonomerBasis) or not isinstance(monomer_Y, HFSMonomerBasis):
        raise TypeError("Hyperfine channel construction requires two HFSMonomerBasis monomers")
    two_J = _integer(two_J, "two_J")
    system_parity = _integer(system_parity, "system_parity", allowed=(-1, 1))
    molecule_exchange = _integer(molecule_exchange, "molecule_exchange", allowed=(-1, 0, 1))
    if two_K_cut is not None:
        two_K_cut = _integer(two_K_cut, "two_K_cut")
    if np.isnan(E_X_cut) or np.isnan(E_Y_cut):
        raise ValueError("Monomer threshold cutoffs cannot be NaN")
    levels_X, levels_Y = _levels(monomer_X, E_X_cut), _levels(monomer_Y, E_Y_cut)
    if molecule_exchange:
        if monomer_X is not monomer_Y:
            raise ValueError("Molecule exchange requires the same HFS monomer object for X and Y")
        if {(i, t) for i, t, _ in levels_X} != {(i, t) for i, t, _ in levels_Y}:
            raise ValueError("Molecule exchange requires identical retained monomer states (exchange-closed cutoffs)")
    channels = []
    for block_X, tau_X, energy_X in levels_X:
        left = monomer_X.blocks[block_X]
        for block_Y, tau_Y, energy_Y in levels_Y:
            right = monomer_Y.blocks[block_Y]
            for two_f12 in range(abs(left.two_f - right.two_f), left.two_f + right.two_f + 1, 2):
                if two_f12 % 2 != two_J % 2:
                    continue
                maximum = min(two_J, two_f12) if two_K_cut is None else min(two_J, two_f12, two_K_cut)
                for two_K in range(two_J % 2, maximum + 1, 2):
                    if two_K == 0 and system_parity * left.parity * right.parity * (-1) ** ((two_f12 - two_J) // 2) != 1:
                        continue
                    channels.append(HFSDiatomDiatomChannel(block_X, tau_X, block_Y, tau_Y, two_f12, two_K, energy_X + energy_Y))
    channels.sort(key=lambda c: (c.E_int, c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_f12, c.two_K))
    basis = HFSDiatomDiatomBasis(tuple(channels), monomer_X, monomer_Y, two_J, system_parity)
    logger.debug("Prepared {} hyperfine 2+2 channels for J={}, P={:+d}", basis.n_channel, two_J / 2, system_parity)
    return adapt_hfs_molecule_exchange(basis, molecule_exchange) if molecule_exchange else basis
