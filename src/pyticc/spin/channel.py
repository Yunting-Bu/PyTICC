"""Unified parity-adapted body-fixed channel basis for X + Y (atom or diatom, FS or HFS)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from numbers import Integral
from typing import TYPE_CHECKING, overload

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.energy import EnergyInput, get_Etot
from pyticc.spin.monomer import Monomer

if TYPE_CHECKING:
    from pyticc.basis.channel import OpenClosedChannels
    from pyticc.system import ChannelSpec


@dataclass(frozen=True)
class SpinChannel:
    r"""One normalized parity-adapted BF channel |beta K; J M P>.

    Formula:
        beta = (zeta_X f_X epsilon_X, zeta_Y f_Y epsilon_Y; f_XY),
        f_X + f_Y = f_XY, f_XY + L = J, 0 <= K <= min(J, f_XY).
    """

    block_X: int
    tau_X: int
    block_Y: int
    tau_Y: int
    two_fXY: int
    two_K: int
    E_int: float

    @property
    def fXY(self) -> float:
        """Return the coupled monomer angular momentum in units of hbar."""
        return self.two_fXY / 2

    @property
    def K(self) -> float:
        """Return physical nonnegative BF projection K for shared CS/NNCC blocking."""
        return self.two_K / 2.0

    @property
    def ladder(self) -> tuple[int, int, int, int, int]:
        """Return the internal quantum numbers preserved by the centrifugal operator."""
        return self.block_X, self.tau_X, self.block_Y, self.tau_Y, self.two_fXY


@dataclass(frozen=True)
class ExchangeAdaptation:
    r"""Sparse complete-monomer exchange expansion for identical X and Y monomers.

    Formula:
        For c = (a, b, f_XY, K), exchange maps |c> to s_c |bar(c)> where
        s_c = P epsilon_a epsilon_b (-1)^(f_a + f_b - f_XY).
        Retain a <= b with |c; eta> = [|c> + eta s_c |bar(c)>] / sqrt[2(1 + delta_ab)].
    """

    eta: int
    source_channels: tuple[SpinChannel, ...]
    source_indices: NDArray[np.int64]
    coefficients: NDArray[np.float64]
    permutation: NDArray[np.int64]
    phases: NDArray[np.float64]


@dataclass(frozen=True)
class SpinChannelBasis(Sequence[SpinChannel]):
    """Unified parity-adapted BF channel basis for fixed (J, P)."""

    channels: tuple[SpinChannel, ...]
    monomer_X: Monomer
    monomer_Y: Monomer
    two_J: int
    system_parity: int
    exchange: ExchangeAdaptation | None = None

    @property
    def n_channel(self) -> int:
        return len(self.channels)

    @property
    def Jtot(self) -> float:
        return self.two_J / 2.0

    @property
    def molecule_exchange(self) -> int:
        return 0 if self.exchange is None else self.exchange.eta

    @property
    def E_int(self) -> NDArray[np.float64]:
        return np.asarray([c.E_int for c in self.channels], dtype=np.float64)

    def open_closed(self, total_energies: EnergyInput) -> OpenClosedChannels:
        from pyticc.basis.channel import OpenClosedChannels

        energies = get_Etot(total_energies)
        return OpenClosedChannels(self.E_int[np.newaxis, :] < energies[:, np.newaxis])

    def signed_K_components(self, index: int) -> tuple[tuple[float, float], ...]:
        """Return (signed K, expansion coefficient) pairs for a channel."""
        return tuple((k / 2, c) for k, c in self.signed_two_K_components(index))

    def signed_two_K_components(self, index: int) -> tuple[tuple[int, float], ...]:
        """Return normalized signed-K expansion ((2K, w+), (-2K, w-)) for one channel."""
        c = self.channels[index]
        if c.two_K == 0:
            return ((0, 1.0),)
        epsilon = self.monomer_X.blocks[c.block_X].parity * self.monomer_Y.blocks[c.block_Y].parity
        phase = self.system_parity * epsilon * (-1) ** ((c.two_fXY - self.two_J) // 2)
        return ((c.two_K, 1.0 / np.sqrt(2.0)), (-c.two_K, phase / np.sqrt(2.0)))

    def __len__(self) -> int:
        return self.n_channel

    @overload
    def __getitem__(self, index: int) -> SpinChannel: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[SpinChannel, ...]: ...

    def __getitem__(self, index: int | slice) -> SpinChannel | tuple[SpinChannel, ...]:
        return self.channels[index]


def _integer(value: int, name: str, *, allowed: tuple[int, ...] | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if (allowed is None and result < 0) or (allowed is not None and result not in allowed):
        raise ValueError(f"Invalid {name}: {result}")
    return result


def _monomer_levels(monomer: Monomer, cutoff: float, selection: ChannelSpec | None, side: str) -> tuple[tuple[int, int, float], ...]:
    if not np.isfinite(monomer.energy_zero):
        raise ValueError("Monomer energy_zero must be finite")
    vmin = getattr(selection, f"vmin_{side}", 0)
    parity = getattr(selection, f"exchange_parity_{side}", 0)
    if isinstance(vmin, tuple) or isinstance(parity, tuple):
        raise ValueError("Single-term monomers require scalar vmin and exchange_parity")
    if parity and (monomer.is_atom or monomer.has_nuclear_spin or monomer.two_S or monomer.two_lambda_abs):
        raise ValueError("Select nuclear exchange symmetry in the monomer for structured states")
    levels = []
    for index, block in enumerate(monomer.blocks):
        if block.v is not None and block.v < vmin:
            continue
        if parity and (-1) ** (block.two_f // 2) != parity:
            continue
        for tau, relative in enumerate(block.relative_energies):
            energy = float((block.reference_energy - monomer.energy_zero) + relative)
            if not np.isfinite(energy):
                raise ValueError("Monomer channel thresholds must be finite")
            if energy <= cutoff:
                levels.append((index, tau, energy))
    return tuple(levels)


def adapt_molecule_exchange(basis: SpinChannelBasis, eta: int) -> SpinChannelBasis:
    """Construct normalized, nonzero identical-monomer exchange eigenchannels."""
    eta = _integer(eta, "molecule exchange eigenvalue", allowed=(-1, 1))
    if basis.exchange is not None:
        raise ValueError("Channel basis is already exchange adapted")
    if basis.monomer_X is not basis.monomer_Y:
        raise ValueError("Exchange adaptation requires the same Monomer object for X and Y")
    source = tuple(basis)
    lookup = {(c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_fXY, c.two_K): i for i, c in enumerate(source)}
    if len(lookup) != len(source):
        raise ValueError("Exchange source channels must be unique")
    retained, positions, weights = [], [], []
    permutation = np.empty(len(source), dtype=np.int64)
    phases = np.empty(len(source), dtype=np.float64)
    for i, c in enumerate(source):
        partner = lookup.get((c.block_Y, c.tau_Y, c.block_X, c.tau_X, c.two_fXY, c.two_K))
        if partner is None:
            raise ValueError("Exchange adaptation requires a channel basis closed under X/Y exchange")
        left, right = basis.monomer_X.blocks[c.block_X], basis.monomer_Y.blocks[c.block_Y]
        phase = basis.system_parity * left.parity * right.parity * (-1) ** ((left.two_f + right.two_f - c.two_fXY) // 2)
        permutation[i], phases[i] = partner, phase
        a, b = (c.block_X, c.tau_X), (c.block_Y, c.tau_Y)
        if a > b or (a == b and eta * phase != 1):
            continue
        retained.append(c)
        positions.append((i, partner))
        weights.append((1.0, 0.0) if a == b else (1.0 / np.sqrt(2.0), eta * phase / np.sqrt(2.0)))
    source_indices = np.asarray(positions, dtype=np.int64).reshape(-1, 2)
    coefficients = np.asarray(weights, dtype=np.float64).reshape(-1, 2)
    for arr in (source_indices, coefficients, permutation, phases):
        arr.setflags(write=False)
    exchange = ExchangeAdaptation(eta, source, source_indices, coefficients, permutation, phases)
    return replace(basis, channels=tuple(retained), exchange=exchange)


def build_spin_channels(
    monomer_X: Monomer,
    monomer_Y: Monomer,
    two_J: int,
    system_parity: int,
    *,
    E_X_cut: float = np.inf,
    E_Y_cut: float = np.inf,
    two_K_cut: int | None = None,
    molecule_exchange: int = 0,
    selection: ChannelSpec | None = None,
) -> SpinChannelBasis:
    """Build normalized parity-adapted BF channels for any two Monomer objects."""
    if not isinstance(monomer_X, Monomer) or not isinstance(monomer_Y, Monomer):
        raise TypeError("build_spin_channels requires two Monomer objects")
    two_J = _integer(two_J, "two_J")
    if not monomer_X.blocks or not monomer_Y.blocks:
        raise ValueError("A monomer selection retained no levels")
    if (monomer_X.blocks[0].two_f + monomer_Y.blocks[0].two_f - two_J) % 2:
        raise ValueError(f"Jtot={two_J / 2:g} is incompatible with the monomer angular momenta")
    system_parity = _integer(system_parity, "system_parity", allowed=(-1, 1))
    molecule_exchange = _integer(molecule_exchange, "molecule_exchange", allowed=(-1, 0, 1))
    if two_K_cut is not None:
        two_K_cut = _integer(two_K_cut, "two_K_cut")
    if np.isnan(E_X_cut) or np.isnan(E_Y_cut):
        raise ValueError("Monomer threshold cutoffs cannot be NaN")

    levels_X = _monomer_levels(monomer_X, E_X_cut, selection, "X")
    levels_Y = _monomer_levels(monomer_Y, E_Y_cut, selection, "Y")
    if molecule_exchange:
        if monomer_X is not monomer_Y:
            raise ValueError("Exchange adaptation requires the same Monomer object for X and Y")
        if {(i, t) for i, t, _ in levels_X} != {(i, t) for i, t, _ in levels_Y}:
            raise ValueError("Exchange adaptation requires identical retained monomer states (exchange-closed cutoffs)")

    channels: list[SpinChannel] = []
    for block_X, tau_X, energy_X in levels_X:
        left = monomer_X.blocks[block_X]
        for block_Y, tau_Y, energy_Y in levels_Y:
            right = monomer_Y.blocks[block_Y]
            for two_fXY in range(abs(left.two_f - right.two_f), left.two_f + right.two_f + 1, 2):
                if two_fXY % 2 != two_J % 2:
                    continue
                kmax = min(two_J, two_fXY) if two_K_cut is None else min(two_J, two_fXY, two_K_cut)
                for two_K in range(two_J % 2, kmax + 1, 2):
                    if two_K == 0 and system_parity * left.parity * right.parity * (-1) ** ((two_fXY - two_J) // 2) != 1:
                        continue
                    channels.append(SpinChannel(block_X, tau_X, block_Y, tau_Y, two_fXY, two_K, energy_X + energy_Y))
    channels.sort(key=lambda c: (c.E_int, c.block_X, c.tau_X, c.block_Y, c.tau_Y, c.two_fXY, c.two_K))
    basis = SpinChannelBasis(tuple(channels), monomer_X, monomer_Y, two_J, system_parity)
    logger.debug("Prepared {} spin channels for J={}, P={:+d}", basis.n_channel, two_J / 2, system_parity)
    return adapt_molecule_exchange(basis, molecule_exchange) if molecule_exchange else basis


def validate_channel_indices(basis: SpinChannelBasis, channel_indices: Sequence[int] | None) -> tuple[int, ...]:
    if not isinstance(basis, SpinChannelBasis):
        raise TypeError("Expected a SpinChannelBasis")
    if channel_indices is None:
        return tuple(range(len(basis)))
    indices = tuple(channel_indices)
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in indices):
        raise ValueError("Channel indices must be integers")
    if any(i < 0 or i >= len(basis) for i in indices):
        raise IndexError("Channel index out of range")
    if len(set(indices)) != len(indices):
        raise ValueError("Channel indices must be unique")
    return tuple(int(i) for i in indices)
