"""Field-dressed space-fixed asymptotic channels for fine-structure atom/diatom + diatom systems."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import sqrt
from numbers import Integral
from typing import TYPE_CHECKING, overload

import numpy as np
from loguru import logger
from numpy.typing import NDArray

if TYPE_CHECKING:
    from pyticc.basis.channel import OpenClosedChannels
    from pyticc.basis.monomer.atom_electric_fs import AtomFSElectricBasis
    from pyticc.basis.monomer.diatom_electric_fs import DiatomFSElectricBasis, FSElectricLevelRef
    from pyticc.energy import EnergyInput
    from pyticc.spin.electric_transform import ElectricTransformBasis
    from pyticc.spin.monomer import SpinMonomerBasis


@dataclass(frozen=True)
class FSElectricChannel:
    r"""
    One field-dressed fine-structure SF asymptotic channel.

    Formula:
        |gamma> = |alpha_X two_m_X> |alpha_Y two_m_Y> |l m_l>,

        m_l = (two_M - two_m_X - two_m_Y) / 2,
        |m_l| <= l <= lmax.

        The orbital projection m_l must be an integer, so
        two_M - two_m_X - two_m_Y is even. Thresholds are

        E_gamma = epsilon_{alpha_X two_m_X} + epsilon_{alpha_Y two_m_Y}

        with both monomer energies relative to their own energy zeros.

    Members:
        two_m_X: int - doubled SF projection of dressed monomer X
        alpha_X: int - dressed-state index inside the X fixed-m block
        two_m_Y: int - doubled SF projection of dressed monomer Y
        alpha_Y: int - dressed-state index inside the Y fixed-m block
        l: int - end-over-end angular momentum
        m_l: int - integer SF projection of l
        E_int: float - channel threshold in atomic units
    """

    two_m_X: int
    alpha_X: int
    two_m_Y: int
    alpha_Y: int
    l: int  # noqa: E741 - l is the conventional end-over-end angular momentum.
    m_l: int
    E_int: float

    @property
    def m_X(self) -> float:
        """Return the SF projection of dressed monomer X."""
        return self.two_m_X / 2.0

    @property
    def m_Y(self) -> float:
        """Return the SF projection of dressed monomer Y."""
        return self.two_m_Y / 2.0

    @property
    def two_m_l(self) -> int:
        """Return twice the integer SF projection of l."""
        return 2 * self.m_l

    def __str__(self) -> str:
        return f"m_X={self.m_X} alpha_X={self.alpha_X} m_Y={self.m_Y} alpha_Y={self.alpha_Y} l={self.l} m_l={self.m_l} E_int={self.E_int:.10f} a.u."


@dataclass(frozen=True)
class FSElectricExchangeAdaptation:
    """Normalized identical-molecule exchange expansion of field-dressed channels."""

    eta: int
    source: FSElectricChannelBasis
    source_indices: NDArray[np.int64]
    coefficients: NDArray[np.float64]

    def matrix(self) -> NDArray[np.float64]:
        """Return the orthonormal expansion matrix with shape (n_source, n_adapted)."""
        out = np.zeros((self.source.n_channel, self.source_indices.shape[0]), dtype=np.float64)
        for column, (indices, values) in enumerate(zip(self.source_indices, self.coefficients, strict=True)):
            np.add.at(out[:, column], indices, values)
        return out


@dataclass(frozen=True)
class FSElectricReflectionAdaptation:
    """Orthonormal M=0 reflection-eigenchannel projection preserving (l, E_int)."""

    sigma: int
    source: FSElectricChannelBasis
    transform: NDArray[np.float64]
    source_transform: ElectricTransformBasis | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class FSElectricChannelBasis(Sequence[FSElectricChannel]):
    """
    Complete field-dressed fine-structure channel basis for one fixed two_M block.

    Members:
        channels: tuple[FSElectricChannel, ...] - channels in ascending
            threshold order
        monomer_X: DiatomFSElectricBasis - field-dressed monomer X
        monomer_Y: DiatomFSElectricBasis - field-dressed monomer Y
        two_M: int - conserved doubled total SF projection
        lmax: int - largest retained end-over-end angular momentum
        E_X_cut: float - monomer-X threshold cutoff in atomic units
        E_Y_cut: float - monomer-Y threshold cutoff in atomic units
    """

    channels: tuple[FSElectricChannel, ...]
    monomer_X: DiatomFSElectricBasis | AtomFSElectricBasis
    monomer_Y: DiatomFSElectricBasis
    two_M: int
    lmax: int
    E_X_cut: float
    E_Y_cut: float
    exchange: FSElectricExchangeAdaptation | None = None
    reflection: FSElectricReflectionAdaptation | None = None
    _E_int: NDArray[np.float64] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        thresholds = np.asarray([channel.E_int for channel in self.channels], dtype=np.float64)
        thresholds.setflags(write=False)
        object.__setattr__(self, "_E_int", thresholds)

    @property
    def n_channel(self) -> int:
        """Return the number of SF channels in this basis."""
        return len(self.channels)

    @property
    def is_atom_diatom(self) -> bool:
        """Return True when monomer_X is a field-free fine-structure atom."""
        return self.monomer_X.monomer.kind == "atom"

    @property
    def electric_strength(self) -> float:
        """Return the electric-field strength in atomic units."""
        return self.monomer_Y.electric_strength

    def level_X(self, channel: FSElectricChannel) -> FSElectricLevelRef:
        """Return monomer_X's field-free level reference for an identity-expanded atom channel."""
        return self.monomer_X.block(channel.two_m_X).levels[channel.alpha_X]

    @property
    def molecule_exchange(self) -> int:
        """Return the identical-molecule exchange eigenvalue, or zero."""
        if self.exchange is not None:
            return self.exchange.eta
        if self.reflection is not None:
            return self.reflection.source.molecule_exchange
        return 0

    @property
    def reflection_symmetry(self) -> int:
        """Return the M=0 reflection eigenvalue (+1 or -1), or zero."""
        return 0 if self.reflection is None else self.reflection.sigma

    @property
    def unadapted_source(self) -> FSElectricChannelBasis:
        """Return the underlying unadapted SF channel basis before symmetry projections."""
        base = self.reflection.source if self.reflection is not None else self
        return base.exchange.source if base.exchange is not None else base

    def adaptation_matrix(self) -> NDArray[np.float64] | None:
        """Return the orthonormal projection from unadapted_source to this basis, or None."""
        if self.reflection is not None:
            base = self.reflection.source
            if base.exchange is not None:
                return base.exchange.matrix() @ self.reflection.transform
            return self.reflection.transform
        if self.exchange is not None:
            return self.exchange.matrix()
        return None

    @property
    def M(self) -> float:
        """Return the conserved doubled total projection as a physical projection."""
        return self.two_M / 2.0

    @property
    def energy_zero(self) -> float:
        """Return the pair threshold zero in atomic units."""
        return self.monomer_X.energy_zero + self.monomer_Y.energy_zero

    @property
    def E_int(self) -> NDArray[np.float64]:
        """Return channel thresholds in atomic units, shape (n_channel,)."""
        return self._E_int

    def open_closed(self, total_energies: EnergyInput) -> OpenClosedChannels:
        """Classify channels as open or closed at each total energy."""
        from pyticc.basis.channel import OpenClosedChannels
        from pyticc.energy import get_Etot

        energies = get_Etot(total_energies)
        return OpenClosedChannels(self._E_int[np.newaxis, :] < energies[:, np.newaxis])

    def __len__(self) -> int:
        return self.n_channel

    @overload
    def __getitem__(self, index: int) -> FSElectricChannel: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[FSElectricChannel, ...]: ...

    def __getitem__(self, index: int | slice) -> FSElectricChannel | tuple[FSElectricChannel, ...]:
        return self.channels[index]


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _retained_monomer_states(
    monomer: DiatomFSElectricBasis | AtomFSElectricBasis,
    cutoff: float,
) -> tuple[tuple[int, tuple[tuple[int, float], ...]], ...]:
    """Return (two_m, ((alpha, relative_energy), ...)) for dressed states within cutoff."""
    retained: list[tuple[int, tuple[tuple[int, float], ...]]] = []
    for block in monomer.blocks:
        energies = block.relative_energies
        count = int(np.searchsorted(energies, cutoff, side="right"))
        if count > 0:
            retained.append((block.two_m, tuple((alpha, float(energies[alpha])) for alpha in range(count))))
    return tuple(retained)


def _required_two_m_values(
    two_M: int,
    lmax: int,
    own_unbuilt: set[int],
    other_possible: set[int],
) -> tuple[int, ...]:
    """Return unbuilt projections that can pair with a possible retained partner."""
    if not own_unbuilt:
        return ()
    required: set[int] = set()
    for other in other_possible:
        for m_l in range(-lmax, lmax + 1):
            two_m = two_M - other - 2 * m_l
            if two_m in own_unbuilt:
                required.add(two_m)
    return tuple(sorted(required))


def adapt_FSElectric_molecule_exchange(
    basis: FSElectricChannelBasis,
    eta: int,
) -> FSElectricChannelBasis:
    """Construct normalized, nonzero identical-monomer exchange eigenchannels."""
    if isinstance(eta, bool) or not isinstance(eta, Integral) or eta not in (-1, 1):
        raise ValueError("molecule exchange eigenvalue must be -1 or 1")
    if basis.exchange is not None or basis.reflection is not None:
        raise ValueError("Channel basis is already symmetry adapted")
    if basis.is_atom_diatom:
        raise ValueError("Atom-diatom systems do not support molecule_exchange")
    if basis.monomer_X is not basis.monomer_Y:
        raise ValueError("Exchange adaptation requires the same field-dressed monomer object for X and Y")

    source = tuple(basis)
    lookup = {(c.two_m_X, c.alpha_X, c.two_m_Y, c.alpha_Y, c.l, c.m_l): i for i, c in enumerate(source)}
    if len(lookup) != len(source):
        raise ValueError("Exchange source channels must be unique")
    retained: list[FSElectricChannel] = []
    positions: list[tuple[int, int]] = []
    weights: list[tuple[float, float]] = []
    for index, channel in enumerate(source):
        partner = lookup.get((channel.two_m_Y, channel.alpha_Y, channel.two_m_X, channel.alpha_X, channel.l, channel.m_l))
        if partner is None:
            raise ValueError("Exchange adaptation requires channels closed under X/Y exchange")
        phase = (-1.0) ** channel.l
        left = (channel.two_m_X, channel.alpha_X)
        right = (channel.two_m_Y, channel.alpha_Y)
        if left > right or (left == right and eta * phase != 1):
            continue
        retained.append(channel)
        positions.append((index, partner))
        weights.append((1.0, 0.0) if left == right else (1.0 / sqrt(2.0), eta * phase / sqrt(2.0)))
    source_indices = np.asarray(positions, dtype=np.int64).reshape(-1, 2)
    coefficients = np.asarray(weights, dtype=np.float64).reshape(-1, 2)
    for array in (source_indices, coefficients):
        array.setflags(write=False)
    exchange = FSElectricExchangeAdaptation(int(eta), basis, source_indices, coefficients)
    return replace(basis, channels=tuple(retained), exchange=exchange)


def adapt_FSElectric_reflection(
    basis: FSElectricChannelBasis,
    sigma: int,
) -> FSElectricChannelBasis:
    """Construct orthonormal M=0 reflection eigenchannels preserving (l, E_int)."""
    from pyticc.spin.electric_transform import (
        build_electric_transform,
        reflection_eigenbasis,
        reflection_matrix,
    )

    if isinstance(sigma, bool) or not isinstance(sigma, Integral) or sigma not in (-1, 1):
        raise ValueError("reflection_symmetry must be -1 or 1")
    if basis.reflection is not None:
        raise ValueError("Channel basis is already reflection adapted")
    if basis.two_M != 0:
        raise ValueError(f"Reflection symmetry blocking requires two_M=0, but got two_M={basis.two_M}")
    if basis.n_channel == 0:
        empty = np.empty((0, 0), dtype=np.float64)
        empty.setflags(write=False)
        return replace(basis, exchange=None, reflection=FSElectricReflectionAdaptation(int(sigma), basis, empty))

    transform = build_electric_transform(basis.monomer_X.monomer, basis.monomer_Y.monomer, basis)
    ref_mat = reflection_matrix(transform)
    plus_cols, minus_cols = reflection_eigenbasis(ref_mat)
    cols = plus_cols if int(sigma) == 1 else minus_cols

    items: list[tuple[tuple[float, int, int, int, int, int, int, int], FSElectricChannel, int]] = []
    for col_idx in range(cols.shape[1]):
        support = np.flatnonzero(np.abs(cols[:, col_idx]) > 1e-10)
        if support.size == 0:
            raise ValueError("Reflection eigenvector has empty support")
        rep = basis[int(support[0])]
        for idx in support[1:]:
            other = basis[int(idx)]
            if other.l != rep.l or not np.isclose(other.E_int, rep.E_int, rtol=0.0, atol=1e-11):
                raise ValueError("Reflection eigenchannel mixes different (l, E_int) sectors")
        key = (rep.E_int, rep.two_m_X, rep.alpha_X, rep.two_m_Y, rep.alpha_Y, rep.l, rep.m_l, col_idx)
        items.append((key, rep, col_idx))
    items.sort(key=lambda entry: entry[0])
    order = np.asarray([entry[2] for entry in items], dtype=np.intp)
    ordered_transform = np.ascontiguousarray(cols[:, order], dtype=np.float64)
    ordered_transform.setflags(write=False)
    retained = tuple(entry[1] for entry in items)
    adaptation = FSElectricReflectionAdaptation(int(sigma), basis, ordered_transform, transform)
    return replace(basis, channels=retained, exchange=None, reflection=adaptation)


def build_FSElectricChannels(
    monomer_X: DiatomFSElectricBasis | AtomFSElectricBasis | SpinMonomerBasis,
    monomer_Y: DiatomFSElectricBasis,
    two_M: int,
    lmax: int,
    *,
    E_X_cut: float = np.inf,
    E_Y_cut: float = np.inf,
    molecule_exchange: int = 0,
    reflection_symmetry: int = 0,
) -> FSElectricChannelBasis:
    r"""
    Enumerate field-dressed fine-structure SF asymptotic channels for A+BC or AB+CD.

    Formula:
        For every retained monomer-X and monomer-Y state and integer orbital projection,

        two_m_l = two_M - two_m_X - two_m_Y,
        m_l = two_m_l / 2,
        |m_l| <= l <= lmax.

        two_m_l must be even, which enforces an integer m_l. A channel is
        retained when its monomer thresholds satisfy

        epsilon_{alpha_X two_m_X} <= E_X_cut,
        epsilon_{alpha_Y two_m_Y} <= E_Y_cut.

        For atom-diatom systems, ``monomer_X`` may be an ``AtomFSElectricBasis``
        or an atomic ``SpinMonomerBasis`` (wrapped automatically with identity
        field-free expansion), the electric field is supplied by ``monomer_Y``,
        and ``molecule_exchange`` is rejected.

        Missing projection blocks are rejected if they can still contribute
        after the partner cutoff. Energies of unbuilt blocks are unknown, so
        they are potentially retained unless the cutoff is negative infinity.

        No total-J or total-parity restriction is applied: a dc electric field
        aligned with SF-Z conserves two_M only.

    Inputs:
        monomer_X: DiatomFSElectricBasis | AtomFSElectricBasis | SpinMonomerBasis -
            field-dressed diatom or field-free fine-structure atom
        monomer_Y: DiatomFSElectricBasis - field-dressed diatomic monomer Y
        two_M: int - conserved doubled total SF projection
        lmax: int - largest retained end-over-end angular momentum
        E_X_cut: float - monomer-X threshold cutoff in atomic units
        E_Y_cut: float - monomer-Y threshold cutoff in atomic units
        molecule_exchange: int - identical-diatom exchange eigenvalue (+1/-1), or 0
        reflection_symmetry: int - M=0 reflection eigenvalue (+1/-1), or 0

    Returns:
        basis: FSElectricChannelBasis - channels in ascending threshold order
    """
    from pyticc.basis.monomer.atom_electric_fs import AtomFSElectricBasis, build_AtomFSElectricBasis
    from pyticc.basis.monomer.diatom_electric_fs import DiatomFSElectricBasis, available_two_m_values
    from pyticc.spin.monomer import SpinMonomerBasis

    if isinstance(monomer_X, SpinMonomerBasis):
        if monomer_X.kind != "atom":
            raise TypeError("Field-dressed channel construction accepts a raw SpinMonomerBasis only for an atom monomer_X")
        resolved_X: DiatomFSElectricBasis | AtomFSElectricBasis = build_AtomFSElectricBasis(monomer_X)
    elif isinstance(monomer_X, DiatomFSElectricBasis | AtomFSElectricBasis):
        resolved_X = monomer_X
    else:
        raise TypeError(
            "Field-dressed channel construction requires a DiatomFSElectricBasis, "
            "AtomFSElectricBasis, or atomic SpinMonomerBasis for monomer_X"
        )
    if not isinstance(monomer_Y, DiatomFSElectricBasis):
        raise TypeError("Field-dressed channel construction requires a DiatomFSElectricBasis monomer_Y")

    two_M = _integer(two_M, "two_M")
    lmax = _integer(lmax, "lmax")
    molecule_exchange = _integer(molecule_exchange, "molecule_exchange")
    reflection_symmetry = _integer(reflection_symmetry, "reflection_symmetry")
    if lmax < 0:
        raise ValueError("lmax must be nonnegative")
    if np.isnan(E_X_cut) or np.isnan(E_Y_cut):
        raise ValueError("Monomer threshold cutoffs cannot be NaN")

    if isinstance(resolved_X, AtomFSElectricBasis):
        if molecule_exchange:
            raise ValueError("Atom-diatom systems do not support molecule_exchange")
    elif not np.isclose(resolved_X.electric_strength, monomer_Y.electric_strength, rtol=1e-12, atol=1e-15):
        raise ValueError(
            f"Both monomers must share the same electric_strength, but got {resolved_X.electric_strength} and {monomer_Y.electric_strength}"
        )

    kept_X = _retained_monomer_states(resolved_X, float(E_X_cut))
    kept_Y = _retained_monomer_states(monomer_Y, float(E_Y_cut))
    unbuilt_X = set(available_two_m_values(resolved_X.monomer)).difference(resolved_X.two_m_values) if E_X_cut > -np.inf else set()
    unbuilt_Y = set(available_two_m_values(monomer_Y.monomer)).difference(monomer_Y.two_m_values) if E_Y_cut > -np.inf else set()
    possible_X = unbuilt_X | {two_m for two_m, _ in kept_X}
    possible_Y = unbuilt_Y | {two_m for two_m, _ in kept_Y}
    missing_X = _required_two_m_values(two_M, lmax, unbuilt_X, possible_Y)
    missing_Y = _required_two_m_values(two_M, lmax, unbuilt_Y, possible_X)
    if missing_X or missing_Y:
        message = f"Field-dressed monomer bases do not cover the required projections: missing two_m_X={missing_X}, missing two_m_Y={missing_Y}"
        logger.error(message)
        raise ValueError(message)

    channels: list[FSElectricChannel] = []
    for two_m_X, states_X in kept_X:
        for two_m_Y, states_Y in kept_Y:
            two_m_l = two_M - two_m_X - two_m_Y
            if two_m_l % 2:
                continue
            m_l = two_m_l // 2
            if abs(m_l) > lmax:
                continue
            ells = range(abs(m_l), lmax + 1)
            channels.extend(
                FSElectricChannel(
                    two_m_X=two_m_X,
                    alpha_X=alpha_X,
                    two_m_Y=two_m_Y,
                    alpha_Y=alpha_Y,
                    l=ell,
                    m_l=m_l,
                    E_int=energy_X + energy_Y,
                )
                for alpha_X, energy_X in states_X
                for alpha_Y, energy_Y in states_Y
                for ell in ells
            )

    channels.sort(key=lambda channel: (channel.E_int, channel.two_m_X, channel.alpha_X, channel.two_m_Y, channel.alpha_Y, channel.l, channel.m_l))
    basis = FSElectricChannelBasis(tuple(channels), resolved_X, monomer_Y, two_M, lmax, float(E_X_cut), float(E_Y_cut))
    if molecule_exchange:
        basis = adapt_FSElectric_molecule_exchange(basis, molecule_exchange)
    if reflection_symmetry:
        basis = adapt_FSElectric_reflection(basis, reflection_symmetry)
    logger.debug("Prepared {} field-dressed fine-structure SF channels for two_M={}", basis.n_channel, two_M)
    return basis


# ----------------------------------------------------------------------------------------
