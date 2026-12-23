from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from time import perf_counter, process_time
from typing import cast, overload

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc.basis.channel import ChannelBasis
from pyticc.basis.kblock import KBlock, build_cs_blocks, build_nncc_blocks
from pyticc.energy import EnergyInput, get_Etot
from pyticc.match.finalize import finalize_K_block, finalize_reactive_scattering, finalize_scattering
from pyticc.propagation.config import Propagation
from pyticc.propagation.delves import propagate_delves
from pyticc.propagation.grid import RadialSector
from pyticc.propagation.runner import propagate, propagate_blocks
from pyticc.result import CoupledStatesResult, FieldFreeBasis, ReactiveScatteringResult, ScatteringResult, Timing
from pyticc.scattering.hamiltonian import ScattHamiltonian
from pyticc.scattering.model import get_scattering_model
from pyticc.scattering.potential import PotentialGrid
from pyticc.scattering.reactive.delves import DelvesHamiltonian
from pyticc.spin.channel import SpinChannelBasis
from pyticc.spin.electric_channel import FSElectricChannelBasis
from pyticc.spin.magnetic_channel import SpinMagneticChannelBasis
from pyticc.system import Approx, ScatteringType, ScattSystem


# ----------------------------------------------------------------------------------------
@overload
def solve(
    problem: ScattSystem,
    Etot: EnergyInput,
    potential_grid: PotentialGrid,
    propagation: Propagation,
) -> ScatteringResult | CoupledStatesResult: ...


# ----------------------------------------------------------------------------------------
@overload
def solve(
    problem: ScattHamiltonian,
    Etot: EnergyInput,
    potential_grid: Sequence[RadialSector],
    propagation: Propagation,
) -> ScatteringResult | CoupledStatesResult: ...


# ----------------------------------------------------------------------------------------
@overload
def solve(
    problem: DelvesHamiltonian,
    Etot: EnergyInput,
    potential_grid: Sequence[RadialSector],
    propagation: Propagation,
) -> ReactiveScatteringResult: ...


# ----------------------------------------------------------------------------------------
def solve(
    problem: ScattSystem | ScattHamiltonian | DelvesHamiltonian,
    Etot: EnergyInput,
    potential_grid: PotentialGrid | Sequence[RadialSector],
    propagation: Propagation,
) -> ScatteringResult | CoupledStatesResult | ReactiveScatteringResult:
    """Build, propagate, and match one scattering problem.

    Inputs:
        problem: ScattSystem | ScattHamiltonian | DelvesHamiltonian - prepared
            fixed-arrangement system or low-level Hamiltonian
        Etot: EnergyInput - total energies in atomic units
        potential_grid: PotentialGrid | Sequence[RadialSector] - precomputed
            fixed-arrangement PES grid or low-level reactive radial sectors
        propagation: Propagation - propagation runtime settings

    Returns:
        result: ScatteringResult | CoupledStatesResult |
            ReactiveScatteringResult - matched fixed-arrangement,
            coupled-states, or reactive result
    """
    if isinstance(problem, ScattSystem):
        if not isinstance(potential_grid, PotentialGrid):
            message = "A ScattSystem solve requires a PotentialGrid"
            logger.error(message)
            raise TypeError(message)
        hamiltonian: ScattHamiltonian | DelvesHamiltonian = _build_hamiltonian(problem, potential_grid)
        radial_sectors = potential_grid.sectors
    else:
        hamiltonian = problem
        radial_sectors = tuple(cast(Sequence[RadialSector], potential_grid))

    energies = get_Etot(Etot)
    if isinstance(hamiltonian, DelvesHamiltonian):
        block_label = (
            f"Jtot={hamiltonian.basis.Jtot}, system_parity={hamiltonian.basis.system_parity:+d}, "
            f"exchange_parity={hamiltonian.basis.exchange_parity:+d}"
        )
        wall_start = perf_counter()
        cpu_start = process_time()
        logger.info(f"Solving reactive {block_label}, primitive={hamiltonian.basis.n_primitive}, energies={energies.size}")
        propagated = propagate_delves(
            hamiltonian,
            energies,
            radial_sectors,
            propagation,
        )
        reactive_result = finalize_reactive_scattering(
            hamiltonian.basis,
            hamiltonian.total_potential,
            propagated,
            energies,
            energy_zero=hamiltonian.energy_zero,
        )
        timing = Timing(wall_seconds=perf_counter() - wall_start, cpu_seconds=process_time() - cpu_start)
        logger.info(f"Solver complete: {timing}")
        return replace(reactive_result, timing=timing)

    basis = hamiltonian.basis
    field_sf = isinstance(basis, FSElectricChannelBasis | SpinMagneticChannelBasis)
    approximation = Approx.EXACT if field_sf else hamiltonian.approx
    if isinstance(basis, SpinMagneticChannelBasis):
        block_label = f"M={basis.M:g}, P={basis.system_parity:+d}"
    elif isinstance(basis, FSElectricChannelBasis):
        block_label = f"M={basis.M:g}"
    else:
        block_label = f"Jtot={basis.Jtot}, system_parity={basis.system_parity:+d}"
    if isinstance(basis, ChannelBasis | SpinChannelBasis | FSElectricChannelBasis | SpinMagneticChannelBasis) and basis.molecule_exchange:
        block_label += f", molecule_exchange={basis.molecule_exchange:+d}"
    if isinstance(basis, FSElectricChannelBasis) and basis.reflection_symmetry:
        block_label += f", reflection_symmetry={basis.reflection_symmetry:+d}"
    wall_start = perf_counter()
    cpu_start = process_time()
    logger.info(f"Solving {block_label}, approx={approximation.value}, channels={basis.n_channel}, energies={energies.size}")

    empty_symmetry_block = (
        isinstance(basis, ChannelBasis | SpinChannelBasis | FSElectricChannelBasis | SpinMagneticChannelBasis)
        and (basis.molecule_exchange != 0 or (isinstance(basis, FSElectricChannelBasis) and basis.reflection_symmetry != 0))
        and basis.n_channel == 0
    )
    if empty_symmetry_block:
        logger.info("No allowed channels in this symmetry block; skipping propagation")
        return _empty_scattering_result(
            basis,
            energies,
            propagation,
            timing=Timing(wall_seconds=perf_counter() - wall_start, cpu_seconds=process_time() - cpu_start),
            reduced_mass=hamiltonian.reduced_mass,
        )

    if approximation is Approx.EXACT:
        Y_device = propagate(hamiltonian, energies, radial_sectors, propagation)
        Y_propagated = np.asarray(Y_device)
        del Y_device
        result: ScatteringResult | CoupledStatesResult = finalize_scattering(
            basis,
            Y_propagated,
            energies,
            hamiltonian.reduced_mass,
            radial_sectors[-1].radial_end,
        )

    else:
        basis_bf = cast(FieldFreeBasis, basis)
        blocks = build_k_blocks(hamiltonian)
        channel_blocks = tuple(block.channel_indices for block in blocks)
        Y_blocks = deque(propagate_blocks(hamiltonian, channel_blocks, energies, radial_sectors, propagation))
        matched_blocks = []
        for block in blocks:
            Y_BF = np.asarray(Y_blocks.popleft())
            matched_blocks.append(
                finalize_K_block(
                    basis_bf,
                    block,
                    Y_BF,
                    energies,
                    hamiltonian.reduced_mass,
                    radial_sectors[-1].radial_end,
                    approx=approximation,
                )
            )
        result = CoupledStatesResult(
            basis=basis_bf,
            Etot=energies,
            approx=approximation,
            blocks=tuple(matched_blocks),
            reduced_mass=float(hamiltonian.reduced_mass),
        )

    timing = Timing(wall_seconds=perf_counter() - wall_start, cpu_seconds=process_time() - cpu_start)
    logger.info(f"Solver complete: {timing}")
    return replace(result, timing=timing)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
_SHARED_FIVE_D_GRID_TYPES = frozenset(
    (
        ScatteringType.SPIN_RESOLVED,
        ScatteringType.DIATOM_DIATOM_ELECTRIC,
        ScatteringType.DIATOM_DIATOM_MAGNETIC,
    )
)
_SHARED_TWO_D_GRID_TYPES = frozenset(
    (
        ScatteringType.SPIN_RESOLVED,
        ScatteringType.ATOM_DIATOM_ELECTRIC,
        ScatteringType.ATOM_DIATOM_MAGNETIC,
    )
)


def _build_hamiltonian(system: ScattSystem, potential_grid: PotentialGrid) -> ScattHamiltonian:
    """Build the geometry-specific Hamiltonian around cached raw PES values."""
    if system.scattering_type is None:
        message = "A ScattSystem solve requires a system built by build_ScattSystem"
        logger.error(message)
        raise TypeError(message)
    compatible = (
        potential_grid.scattering_type is system.scattering_type
        or (system.scattering_type in _SHARED_FIVE_D_GRID_TYPES and potential_grid.scattering_type in _SHARED_FIVE_D_GRID_TYPES)
        or (system.scattering_type in _SHARED_TWO_D_GRID_TYPES and potential_grid.scattering_type in _SHARED_TWO_D_GRID_TYPES)
    )
    if not compatible:
        message = f"System type {system.scattering_type.value} cannot use a {potential_grid.scattering_type.value} potential grid"
        logger.error(message)
        raise TypeError(message)
    model = get_scattering_model(system.scattering_type)
    return model.build_hamiltonian(system, potential_grid=potential_grid)


# ----------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------
def build_k_blocks(hamiltonian: ScattHamiltonian) -> tuple[KBlock, ...]:
    """Build CS or NNCC propagation blocks for one Hamiltonian."""
    approximation = hamiltonian.approx
    basis = cast(FieldFreeBasis, hamiltonian.basis)
    if approximation is Approx.CS:
        return build_cs_blocks(basis)
    if approximation is Approx.NNCC:
        return build_nncc_blocks(basis, hamiltonian.K_delta)

    message = f"Coupled-states blocks require approx='cs' or 'nncc', but got {approximation.value!r}"
    logger.error(message)
    raise ValueError(message)


# ----------------------------------------------------------------------------------------


def _empty_scattering_result(
    basis: ChannelBasis | SpinChannelBasis | FSElectricChannelBasis | SpinMagneticChannelBasis,
    energies: NDArray[np.float64],
    propagation: Propagation,
    timing: Timing | None = None,
    reduced_mass: float | None = None,
) -> ScatteringResult:
    empty_logD = (
        np.empty((energies.size, 0, 0), dtype=np.complex128) if propagation.mode == "capture" else np.empty((energies.size, 0, 0), dtype=np.float64)
    )
    return ScatteringResult(
        basis=basis,
        Etot=energies,
        Y_propagated=empty_logD,
        asymptotic_transform=np.empty((0, 0)),
        L=np.empty(0),
        Smat=tuple(np.empty((0, 0), dtype=np.complex128) for _ in energies),
        timing=timing or Timing(wall_seconds=0.0, cpu_seconds=0.0),
        reduced_mass=None if reduced_mass is None else float(reduced_mass),
    )
