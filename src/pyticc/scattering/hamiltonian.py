from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

import jax
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.channel import ChannelBasis
from pyticc.matrix.centrifugal import get_Umat_BF, get_Umat_ElectricSF, get_Umat_spin_BF
from pyticc.matrix.interaction.projection import interaction_workspace
from pyticc.spin.channel import SpinChannelBasis
from pyticc.spin.electric_channel import FSElectricChannelBasis
from pyticc.spin.magnetic_channel import SpinMagneticChannelBasis
from pyticc.system import Approx

HamiltonianArray = NDArray[np.float64] | NDArray[np.complex128]
Interaction = Callable[[float | NDArray[np.float64]], HamiltonianArray]
BlockInteraction = Callable[[NDArray[np.float64], tuple[tuple[int, ...], ...]], tuple[HamiltonianArray, ...]]
DeviceBlockInteraction = Callable[[NDArray[np.float64], tuple[tuple[int, ...], ...], JaxDevice], tuple[jax.Array, ...]]
ScatteringBasis = ChannelBasis | SpinChannelBasis | FSElectricChannelBasis | SpinMagneticChannelBasis


@dataclass(frozen=True)
class ScattHamiltonian:
    """Scattering Hamiltonian projected onto one channel basis."""

    basis: ScatteringBasis
    reduced_mass: float
    interaction: Interaction
    approx: Approx = Approx.EXACT
    K_delta: int = 1
    block_interaction: BlockInteraction | None = None
    device_block_interaction: DeviceBlockInteraction | None = None
    potential_grid_size: int = 0
    interaction_itemsize: int = 8

    def __post_init__(self) -> None:
        if (
            isinstance(self.basis, ChannelBasis | SpinChannelBasis | FSElectricChannelBasis | SpinMagneticChannelBasis)
            and self.basis.molecule_exchange
            and self.approx is not Approx.EXACT
        ):
            raise ValueError("Molecule-exchange channels currently support only exact CC, not CS/NNCC")
        if self.K_delta < 1:
            message = f"K_delta must be positive, but got {self.K_delta}"
            logger.error(message)
            raise ValueError(message)
        if self.interaction_itemsize < 1:
            raise ValueError(f"interaction_itemsize must be positive, but got {self.interaction_itemsize}")

    @property
    def E_int(self) -> NDArray[np.float64]:
        return self.basis.E_int

    def centrifugal(self, channel_indices: Sequence[int] | None = None) -> NDArray[np.float64]:
        if isinstance(self.basis, FSElectricChannelBasis | SpinMagneticChannelBasis):
            return get_Umat_ElectricSF(self.basis, channel_indices)
        if isinstance(self.basis, SpinChannelBasis):
            return get_Umat_spin_BF(self.basis, channel_indices, coriolis=self.approx is not Approx.CS)
        return get_Umat_BF(self.basis, channel_indices)

    @property
    def U(self) -> NDArray[np.float64]:
        return self.centrifugal()

    def V(self, R: float | NDArray[np.float64]) -> HamiltonianArray:
        return cast(HamiltonianArray, np.asarray(self.interaction(R)))

    def V_blocks(
        self,
        radial_points: NDArray[np.float64],
        channel_blocks: tuple[tuple[int, ...], ...],
        device: JaxDevice | None = None,
        *,
        workspace_bytes: int | None = None,
    ) -> tuple[HamiltonianArray | jax.Array, ...]:
        with interaction_workspace(workspace_bytes):
            if device is not None and device.platform == "gpu" and self.device_block_interaction is not None:
                return self.device_block_interaction(radial_points, channel_blocks, device)
            if self.block_interaction is not None:
                return self.block_interaction(radial_points, channel_blocks)
            matrices = self.V(radial_points)
            full_indices = tuple(range(self.basis.n_channel))
            if len(channel_blocks) == 1 and channel_blocks[0] == full_indices:
                return (matrices,)
            return tuple(matrices[:, indices, :][:, :, indices] for indices in channel_blocks)

    def H(self, R: float, channel_indices: Sequence[int] | None = None) -> HamiltonianArray:
        indices = tuple(range(self.basis.n_channel)) if channel_indices is None else tuple(channel_indices)
        positions = np.asarray(indices, dtype=np.int64)
        matrix = self.V(R)[np.ix_(positions, positions)].copy()
        matrix += self.centrifugal(indices) / (2.0 * self.reduced_mass * R**2)
        diagonal = np.diag_indices(len(indices))
        matrix[diagonal] += self.E_int[positions]
        return matrix

    def W(self, R: float, Etot: float, channel_indices: Sequence[int] | None = None) -> HamiltonianArray:
        matrix = 2.0 * self.reduced_mass * self.H(R, channel_indices)
        diagonal = np.diag_indices(matrix.shape[0])
        matrix[diagonal] -= 2.0 * self.reduced_mass * Etot
        return matrix
