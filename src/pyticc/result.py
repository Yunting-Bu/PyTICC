from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.channel import ChannelBasis, OpenClosedChannels
from pyticc.basis.kblock import KBlock
from pyticc.match.delves import DelvesAsymptoticBasis
from pyticc.spin.channel import SpinChannelBasis
from pyticc.spin.electric_channel import ElectricChannelBasis
from pyticc.system import Approx

LogDArray = NDArray[np.float64] | NDArray[np.complex128]
ScatteringBasis = ChannelBasis | SpinChannelBasis | ElectricChannelBasis
FieldFreeBasis = ChannelBasis | SpinChannelBasis


def _transform_logD(Ymat: LogDArray, transform: NDArray[np.float64]) -> LogDArray:
    return np.einsum("ia,...ij,jb->...ab", transform, Ymat, transform, optimize=True)


@dataclass(frozen=True, slots=True)
class Timing:
    """Elapsed solver wall-clock and process CPU times in seconds."""

    wall_seconds: float
    cpu_seconds: float

    def __str__(self) -> str:
        return f"wall={self.wall_seconds:.3f} s, CPU={self.cpu_seconds:.3f} s"


@dataclass(frozen=True)
class ScatteringResult:
    """Exact scattering result in one conserved-quantity block."""

    basis: ScatteringBasis
    Etot: NDArray[np.float64]
    Y_propagated: LogDArray
    asymptotic_transform: NDArray[np.float64]
    L: NDArray[np.float64]
    Smat: tuple[NDArray[np.complex128], ...]
    timing: Timing | None = None
    reduced_mass: float | None = None

    @property
    def molecule_exchange(self) -> int:
        return self.basis.molecule_exchange

    @property
    def open_closed(self) -> OpenClosedChannels:
        return self.basis.open_closed(self.Etot)

    @property
    def Y_asymptotic(self) -> LogDArray:
        return _transform_logD(self.Y_propagated, self.asymptotic_transform)

    @property
    def open_channel_indices(self) -> tuple[NDArray[np.int64], ...]:
        return tuple(np.asarray(np.flatnonzero(mask), dtype=np.int64) for mask in self.open_closed.open_mask)


@dataclass(frozen=True)
class ReactiveScatteringResult:
    """Exact Delves reactive-scattering result in one conserved-quantity block."""

    basis: DelvesAsymptoticBasis
    Etot: NDArray[np.float64]
    Y_propagated: LogDArray
    Y_asymptotic: LogDArray
    Smat: tuple[NDArray[np.complex128], ...]
    rho_final: float
    surface_rho: float
    radial_points: NDArray[np.float64]
    timing: Timing | None = None
    energy_zero: float = 0.0
    Jtot: int | None = None
    system_parity: int | None = None
    exchange_parity: int = 0
    masses: tuple[float, float, float] | None = None

    @property
    def arrangement_reduced_masses(self) -> tuple[float, float, float] | None:
        """Return translational reduced masses (mu_1, mu_2, mu_3) for A+BC, B+CA, C+AB."""
        if self.masses is None:
            return None
        mA, mB, mC = self.masses
        total = mA + mB + mC
        return (mA * (mB + mC) / total, mB * (mC + mA) / total, mC * (mA + mB) / total)

    @property
    def open_channel_indices(self) -> tuple[NDArray[np.int64], ...]:
        return tuple(np.asarray(np.flatnonzero(self.basis.energies < energy), dtype=np.int64) for energy in self.Etot)


@dataclass(frozen=True)
class KBlockResult:
    """Matched result for one CS or NNCC propagation block."""

    block: KBlock
    open_channel_indices: tuple[NDArray[np.int64], ...]
    Y_BF: LogDArray
    Bmat: NDArray[np.float64]
    L: NDArray[np.float64]
    Smat_asymptotic: tuple[NDArray[np.complex128], ...]

    @property
    def Y_asymptotic(self) -> LogDArray:
        return _transform_logD(self.Y_BF, self.Bmat)

    @property
    def Smat_BF(self) -> tuple[NDArray[np.complex128], ...]:
        block_positions = {global_index: local_index for local_index, global_index in enumerate(self.block.channel_indices)}
        matrices: list[NDArray[np.complex128]] = []
        for open_indices, Smat in zip(self.open_channel_indices, self.Smat_asymptotic, strict=True):
            local_open = np.asarray([block_positions[int(index)] for index in open_indices], dtype=np.int64)
            B_open = self.Bmat[np.ix_(local_open, local_open)]
            matrices.append(np.asarray(B_open @ Smat @ B_open.T, dtype=np.complex128))
        return tuple(matrices)


@dataclass(frozen=True)
class CoupledStatesResult:
    """Field-free CS or NNCC result for one Jtot and system-parity block."""

    basis: FieldFreeBasis
    Etot: NDArray[np.float64]
    approx: Approx
    blocks: tuple[KBlockResult, ...]
    timing: Timing | None = None
    reduced_mass: float | None = None

    @property
    def molecule_exchange(self) -> int:
        return self.basis.molecule_exchange

    @property
    def open_closed(self) -> OpenClosedChannels:
        return self.basis.open_closed(self.Etot)
