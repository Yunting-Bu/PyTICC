"""Hamiltonian assembly shared by scalar BF geometries."""

from collections.abc import Callable, Sequence
from math import prod
from typing import cast

import jax
import numpy as np
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.channel import ChannelBasis
from pyticc.matrix.interaction import VBasisBF, VBasisDevice, contract, contract_device, device_basis
from pyticc.scattering.hamiltonian import ScattHamiltonian
from pyticc.scattering.potential import PotentialGrid
from pyticc.system import ScattSystem

Radial = float | Sequence[float] | NDArray[np.float64]


def scalar_hamiltonian(
    system: ScattSystem,
    basis: ChannelBasis,
    V_basis: VBasisBF,
    evaluate: Callable[[Radial], NDArray[np.float64]],
    potential_grid: PotentialGrid | None,
) -> ScattHamiltonian:
    """Contract a scalar grid once per radial batch, sharing the device basis across blocks."""
    device_bases: dict[tuple[str, int], VBasisDevice] = {}

    def Vgrid(radial_points: Radial) -> NDArray[np.float64]:
        if potential_grid is None:
            return evaluate(radial_points)
        return cast(NDArray[np.float64], potential_grid.take(radial_points))

    def Vmat(radial_points: float | Sequence[float] | NDArray[np.float64]) -> NDArray[np.float64]:
        """Contract the PES grid into the channel basis."""
        return contract(V_basis, Vgrid(radial_points))

    def V_blocks(
        radial_points: NDArray[np.float64],
        channel_blocks: tuple[tuple[int, ...], ...],
    ) -> tuple[NDArray[np.float64], ...]:
        """Contract one shared PES grid into several channel blocks."""
        values = Vgrid(radial_points)
        return tuple(contract(V_basis, values, indices) for indices in channel_blocks)

    def V_blocks_device(radial_points: NDArray[np.float64], channel_blocks: tuple[tuple[int, ...], ...], device: JaxDevice) -> tuple[jax.Array, ...]:
        """Contract channel blocks from host or device-resident PES values."""
        key = (device.platform, device.id)
        if key not in device_bases:
            device_bases[key] = device_basis(V_basis, device)
        values = (
            Vgrid(radial_points)
            if potential_grid is None
            else cast(NDArray[np.float64] | jax.Array, potential_grid.take_device(radial_points, device))
        )
        return tuple(contract_device(V_basis, device_bases[key], values, device, indices) for indices in channel_blocks)

    return ScattHamiltonian(
        basis=basis,
        reduced_mass=system.reduced_mass,
        interaction=Vmat,
        approx=system.approx,
        K_delta=system.K_delta,
        block_interaction=V_blocks,
        device_block_interaction=V_blocks_device,
        potential_grid_size=prod(V_basis.grid_shape),
    )
