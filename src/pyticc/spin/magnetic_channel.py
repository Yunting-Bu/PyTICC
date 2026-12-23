"""Field-dressed hyperfine space-fixed channels for magnetic-field X + Y scattering."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import sqrt
from numbers import Integral
from typing import TYPE_CHECKING, overload

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.basis.monomer.spin_magnetic import SpinMagneticMonomerBasis, available_magnetic_keys

if TYPE_CHECKING:
    from pyticc.basis.channel import OpenClosedChannels
    from pyticc.energy import EnergyInput


@dataclass(frozen=True)
class SpinMagneticChannel:
    r"""One field-dressed hyperfine SF asymptotic channel.

    Formula:
        |c> = |alpha_X m_X epsilon_X> |alpha_Y m_Y epsilon_Y> |L m_L>,

        m_X + m_Y + m_L = M,
        epsilon_X epsilon_Y (-1)^L = P,
        |m_L| <= L <= lmax.

    Members:
        two_m_X, two_m_Y: twice the signed monomer projections
        parity_X, parity_Y: inversion eigenvalues of the dressed states
        alpha_X, alpha_Y: zero-based ranks within the respective projection and parity blocks
        l, m_l: orbital angular momentum and its SF projection in hbar units
        E_int: pair threshold in Hartree relative to the sum of the monomer zeros
    """

    two_m_X: int
    parity_X: int
    alpha_X: int
    two_m_Y: int
    parity_Y: int
    alpha_Y: int
    l: int  # noqa: E741
    m_l: int
    E_int: float

    @property
    def m_X(self) -> float:
        """Signed projection of monomer X in hbar units."""
        return self.two_m_X / 2.0

    @property
    def m_Y(self) -> float:
        """Signed projection of monomer Y in hbar units."""
        return self.two_m_Y / 2.0

    @property
    def two_m_l(self) -> int:
        """Twice the signed orbital projection."""
        return 2 * self.m_l

    def __str__(self) -> str:
        return (
            f"m_X={self.m_X} eps_X={self.parity_X:+d} alpha_X={self.alpha_X} "
            f"m_Y={self.m_Y} eps_Y={self.parity_Y:+d} alpha_Y={self.alpha_Y} "
            f"l={self.l} m_l={self.m_l} E_int={self.E_int:.10f} a.u."
        )


@dataclass(frozen=True)
class SpinMagneticExchangeAdaptation:
    """Normalized identical-molecule exchange expansion of magnetic SF channels.

    Members:
        eta: exchange eigenvalue +1 or -1
        source: unadapted channel basis
        source_indices: original and swapped row indices, shape (n_adapted, 2)
        coefficients: corresponding real amplitudes, shape (n_adapted, 2)
    """

    eta: int
    source: SpinMagneticChannelBasis
    source_indices: NDArray[np.int64]
    coefficients: NDArray[np.float64]

    def __post_init__(self) -> None:
        indices = np.array(self.source_indices, dtype=np.int64, copy=True)
        values = np.array(self.coefficients, dtype=np.float64, copy=True)
        if indices.ndim != 2 or indices.shape[1] != 2 or values.shape != indices.shape:
            raise ValueError("Exchange adaptation arrays must have shape (n_adapted, 2)")
        indices.setflags(write=False)
        values.setflags(write=False)
        object.__setattr__(self, "source_indices", indices)
        object.__setattr__(self, "coefficients", values)

    def matrix(self) -> NDArray[np.float64]:
        """Return the orthonormal expansion matrix with shape (n_source, n_adapted)."""
        out = np.zeros((self.source.n_channel, self.source_indices.shape[0]), dtype=np.float64)
        for column, (indices, values) in enumerate(zip(self.source_indices, self.coefficients, strict=True)):
            np.add.at(out[:, column], indices, values)
        return out


@dataclass(frozen=True)
class SpinMagneticChannelBasis(Sequence[SpinMagneticChannel]):
    """Field-dressed hyperfine SF channel basis for fixed (two_M, P).

    Members:
        channels: states ordered by increasing pair threshold
        monomer_X, monomer_Y: dressed bases at a common signed field
        two_M, system_parity: doubled total projection and inversion eigenvalue
        lmax: inclusive orbital angular momentum cutoff
        E_X_cut, E_Y_cut: monomer threshold limits in Hartree
        exchange: optional expansion in the unadapted basis
    """

    channels: tuple[SpinMagneticChannel, ...]
    monomer_X: SpinMagneticMonomerBasis
    monomer_Y: SpinMagneticMonomerBasis
    two_M: int
    system_parity: int
    lmax: int
    E_X_cut: float
    E_Y_cut: float
    exchange: SpinMagneticExchangeAdaptation | None = None
    _E_int: NDArray[np.float64] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        thresholds = np.asarray([channel.E_int for channel in self.channels], dtype=np.float64)
        thresholds.setflags(write=False)
        object.__setattr__(self, "_E_int", thresholds)

    @property
    def n_channel(self) -> int:
        """Number of retained scattering channels."""
        return len(self.channels)

    @property
    def is_atom_diatom(self) -> bool:
        """Whether X is an atom and Y is a diatom."""
        return self.monomer_X.is_atom

    @property
    def magnetic_strength(self) -> float:
        """Common signed axial field in atomic units."""
        return self.monomer_Y.magnetic_strength

    @property
    def M(self) -> float:
        """Total SF projection in hbar units."""
        return self.two_M / 2.0

    @property
    def molecule_exchange(self) -> int:
        """Exchange eigenvalue or zero for unadapted channels."""
        return 0 if self.exchange is None else self.exchange.eta

    @property
    def energy_zero(self) -> float:
        """Sum of the absolute monomer energy references in Hartree."""
        return self.monomer_X.energy_zero + self.monomer_Y.energy_zero

    @property
    def E_int(self) -> NDArray[np.float64]:
        """Read-only channel thresholds in Hartree, in propagation order."""
        return self._E_int

    @property
    def unadapted_source(self) -> SpinMagneticChannelBasis:
        """Return the channels before exchange adaptation."""
        return self.exchange.source if self.exchange is not None else self

    def adaptation_matrix(self) -> NDArray[np.float64] | None:
        """Return the source-to-adapted expansion columns, or None without exchange."""
        return self.exchange.matrix() if self.exchange is not None else None

    def open_closed(self, total_energies: EnergyInput) -> OpenClosedChannels:
        """Return the energy-by-channel mask for total energies strictly above threshold."""
        from pyticc.basis.channel import OpenClosedChannels
        from pyticc.energy import get_Etot

        energies = get_Etot(total_energies)
        return OpenClosedChannels(self._E_int[np.newaxis, :] < energies[:, np.newaxis])

    def __len__(self) -> int:
        return self.n_channel

    @overload
    def __getitem__(self, index: int) -> SpinMagneticChannel: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[SpinMagneticChannel, ...]: ...

    def __getitem__(self, index: int | slice) -> SpinMagneticChannel | tuple[SpinMagneticChannel, ...]:
        return self.channels[index]


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _retained_magnetic_states(
    monomer: SpinMagneticMonomerBasis,
    cutoff: float,
) -> tuple[tuple[int, int, tuple[tuple[int, float], ...]], ...]:
    retained: list[tuple[int, int, tuple[tuple[int, float], ...]]] = []
    for block in monomer.blocks:
        energies = block.relative_energies
        count = int(np.searchsorted(energies, cutoff, side="right"))
        if count > 0:
            retained.append((block.two_m, block.parity, tuple((alpha, float(energies[alpha])) for alpha in range(count))))
    return tuple(retained)


def _required_missing_keys(
    own_missing: set[tuple[int, int]],
    other_possible: set[tuple[int, int]],
    two_M: int,
    system_parity: int,
    lmax: int,
) -> tuple[tuple[int, int], ...]:
    """Return unbuilt (two_m, parity) keys that could couple into (two_M, system_parity, lmax)."""
    if not own_missing:
        return ()
    required: set[tuple[int, int]] = set()
    for other_m, other_p in other_possible:
        for ell in range(0, lmax + 1):
            needed_p = system_parity * other_p * (-1 if ell % 2 else 1)
            for m_l in range(-ell, ell + 1):
                key = (two_M - other_m - 2 * m_l, needed_p)
                if key in own_missing:
                    required.add(key)
    return tuple(sorted(required))


def adapt_SpinMagnetic_molecule_exchange(
    basis: SpinMagneticChannelBasis,
    eta: int,
) -> SpinMagneticChannelBasis:
    r"""Construct normalized exchange eigenchannels at fixed projection and parity.

    Formula:
        |ab;eta> = (|ab> + eta (-1)^L |ba>) / sqrt[2(1+delta_ab)].
        Here a and b are orthonormal dressed monomer states, and exchange
        reverses the separation vector. For a=b only eta=(-1)^L survives.

    Inputs:
        basis: unadapted basis closed under monomer exchange
        eta: desired exchange eigenvalue +1 or -1

    Returns:
        Adapted channels and the two source amplitudes per channel.
    """
    eta_int = _integer(eta, "molecule_exchange")
    if eta_int not in (-1, 1):
        raise ValueError("molecule exchange eigenvalue must be -1 or 1")
    if basis.exchange is not None:
        raise ValueError("Channel basis is already symmetry adapted")
    if basis.is_atom_diatom:
        raise ValueError("Atom-diatom systems do not support molecule_exchange")
    if basis.monomer_X is not basis.monomer_Y:
        raise ValueError("Exchange adaptation requires the same field-dressed monomer object for X and Y")

    source = tuple(basis)
    lookup = {(c.two_m_X, c.parity_X, c.alpha_X, c.two_m_Y, c.parity_Y, c.alpha_Y, c.l, c.m_l): i for i, c in enumerate(source)}
    if len(lookup) != len(source):
        raise ValueError("Exchange source channels must be unique")
    retained: list[SpinMagneticChannel] = []
    positions: list[tuple[int, int]] = []
    weights: list[tuple[float, float]] = []
    for index, channel in enumerate(source):
        partner = lookup.get(
            (channel.two_m_Y, channel.parity_Y, channel.alpha_Y, channel.two_m_X, channel.parity_X, channel.alpha_X, channel.l, channel.m_l)
        )
        if partner is None:
            raise ValueError("Exchange adaptation requires channels closed under X/Y exchange")
        phase = (-1.0) ** channel.l
        left = (channel.two_m_X, channel.parity_X, channel.alpha_X)
        right = (channel.two_m_Y, channel.parity_Y, channel.alpha_Y)
        if left > right or (left == right and eta_int * phase != 1):
            continue
        retained.append(channel)
        positions.append((index, partner))
        weights.append((1.0, 0.0) if left == right else (1.0 / sqrt(2.0), eta_int * phase / sqrt(2.0)))
    source_indices = np.asarray(positions, dtype=np.int64).reshape(-1, 2)
    coefficients = np.asarray(weights, dtype=np.float64).reshape(-1, 2)
    exchange = SpinMagneticExchangeAdaptation(eta_int, basis, source_indices, coefficients)
    return replace(basis, channels=tuple(retained), exchange=exchange)


def build_SpinMagneticChannels(
    monomer_X: SpinMagneticMonomerBasis,
    monomer_Y: SpinMagneticMonomerBasis,
    two_M: int,
    system_parity: int,
    lmax: int,
    *,
    E_X_cut: float = np.inf,
    E_Y_cut: float = np.inf,
    molecule_exchange: int = 0,
) -> SpinMagneticChannelBasis:
    r"""Enumerate field-dressed hyperfine SF channels for magnetic-field A+BC or AB+CD.

    Inputs:
        monomer_X: SpinMagneticMonomerBasis - dressed atomic or diatomic monomer X
        monomer_Y: SpinMagneticMonomerBasis - dressed diatomic monomer Y
        two_M: int - conserved doubled total SF projection
        system_parity: int - conserved total parity P (+1 or -1)
        lmax: int - largest retained end-over-end angular momentum
        E_X_cut, E_Y_cut: monomer threshold cutoffs in atomic units
        molecule_exchange: int - identical-diatom exchange eigenvalue (+1/-1), or 0

    Returns:
        basis: SpinMagneticChannelBasis - channels sorted by threshold
    """
    if not isinstance(monomer_X, SpinMagneticMonomerBasis) or not isinstance(monomer_Y, SpinMagneticMonomerBasis):
        raise TypeError("Magnetic channel construction requires SpinMagneticMonomerBasis monomers")
    if not monomer_Y.is_diatom:
        raise TypeError("Magnetic channel construction requires a diatomic monomer_Y")
    if not (monomer_X.is_atom or monomer_X.is_diatom):
        raise TypeError("monomer_X must be an atom or diatom magnetic basis")
    two_M_int = _integer(two_M, "two_M")
    lmax_int = _integer(lmax, "lmax")
    parity = _integer(system_parity, "system_parity")
    exchange = _integer(molecule_exchange, "molecule_exchange")
    if parity not in (-1, 1):
        raise ValueError("system_parity must be -1 or +1")
    if lmax_int < 0:
        raise ValueError("lmax must be nonnegative")
    if exchange not in (-1, 0, 1):
        raise ValueError("molecule_exchange must be -1, 0, or 1")
    if np.isnan(E_X_cut) or np.isnan(E_Y_cut):
        raise ValueError("Monomer threshold cutoffs cannot be NaN")
    if not np.isclose(monomer_X.magnetic_strength, monomer_Y.magnetic_strength, rtol=1e-12, atol=1e-15):
        raise ValueError(
            f"Both monomers must share the same magnetic_strength, but got {monomer_X.magnetic_strength} and {monomer_Y.magnetic_strength}"
        )
    atom_diatom = monomer_X.is_atom
    if atom_diatom and exchange:
        raise ValueError("Atom-diatom systems do not support molecule_exchange")
    if exchange and monomer_X is not monomer_Y:
        raise ValueError("Molecule exchange requires the same field-dressed monomer object for X and Y")
    if exchange and E_X_cut != E_Y_cut:
        raise ValueError("Molecule exchange requires exchange-closed equal monomer energy cutoffs")

    kept_X = _retained_magnetic_states(monomer_X, float(E_X_cut))
    kept_Y = _retained_magnetic_states(monomer_Y, float(E_Y_cut))
    available_X = set(available_magnetic_keys(monomer_X.monomer))
    available_Y = set(available_magnetic_keys(monomer_Y.monomer))
    if E_X_cut > -np.inf:
        missing_X = _required_missing_keys(available_X - set(monomer_X.two_m_parity_keys), available_Y, two_M_int, parity, lmax_int)
        if missing_X:
            logger.warning("Magnetic monomer_X omits {} coupled (two_m, parity) blocks; channels use retained blocks only", len(missing_X))
    if E_Y_cut > -np.inf:
        missing_Y = _required_missing_keys(available_Y - set(monomer_Y.two_m_parity_keys), available_X, two_M_int, parity, lmax_int)
        if missing_Y:
            logger.warning("Magnetic monomer_Y omits {} coupled (two_m, parity) blocks; channels use retained blocks only", len(missing_Y))

    channels: list[SpinMagneticChannel] = []
    for two_m_X, parity_X, states_X in kept_X:
        for two_m_Y, parity_Y, states_Y in kept_Y:
            two_m_l = two_M_int - two_m_X - two_m_Y
            if two_m_l % 2:
                continue
            m_l = two_m_l // 2
            if abs(m_l) > lmax_int:
                continue
            for ell in range(abs(m_l), lmax_int + 1):
                if parity_X * parity_Y * (-1) ** ell != parity:
                    continue
                for alpha_X, energy_X in states_X:
                    for alpha_Y, energy_Y in states_Y:
                        channels.append(
                            SpinMagneticChannel(
                                two_m_X=two_m_X,
                                parity_X=parity_X,
                                alpha_X=alpha_X,
                                two_m_Y=two_m_Y,
                                parity_Y=parity_Y,
                                alpha_Y=alpha_Y,
                                l=ell,
                                m_l=m_l,
                                E_int=energy_X + energy_Y,
                            )
                        )

    channels.sort(
        key=lambda channel: (
            channel.E_int,
            channel.two_m_X,
            channel.parity_X,
            channel.alpha_X,
            channel.two_m_Y,
            channel.parity_Y,
            channel.alpha_Y,
            channel.l,
            channel.m_l,
        )
    )
    basis = SpinMagneticChannelBasis(
        channels=tuple(channels),
        monomer_X=monomer_X,
        monomer_Y=monomer_Y,
        two_M=two_M_int,
        system_parity=parity,
        lmax=lmax_int,
        E_X_cut=float(E_X_cut),
        E_Y_cut=float(E_Y_cut),
    )
    if exchange:
        basis = adapt_SpinMagnetic_molecule_exchange(basis, exchange)
    logger.debug("Prepared {} magnetic-field-dressed hyperfine SF channels for two_M={}, P={:+d}", basis.n_channel, two_M_int, parity)
    return basis
