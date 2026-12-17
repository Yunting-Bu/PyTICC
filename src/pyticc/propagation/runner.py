from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from math import ceil
from time import perf_counter
from typing import TYPE_CHECKING, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.channel import ChannelBasis
from pyticc.energy import EnergyInput, get_Etot
from pyticc.propagation.config import Propagation
from pyticc.propagation.device import resolve_device
from pyticc.propagation.grid import RadialSector, iter_radial_windows, radial_window_size
from pyticc.propagation.logd import (
    initialize_logD_energies,
    propagate_logD_points,
)
from pyticc.spin.channel import SpinChannelBasis
from pyticc.spin.electric_channel import FSElectricChannelBasis

if TYPE_CHECKING:
    from pyticc.scattering.hamiltonian import ScattHamiltonian

InteractionMatrix: TypeAlias = NDArray[np.float64] | NDArray[np.complex128] | jax.Array
InteractionProvider = Callable[[NDArray[np.float64], tuple[tuple[int, ...], ...], JaxDevice], tuple[InteractionMatrix, ...]]
RadialWindow: TypeAlias = tuple[tuple[RadialSector, ...], NDArray[np.float64]]
InteractionWindow: TypeAlias = tuple[
    tuple[RadialSector, ...],
    NDArray[np.float64],
    NDArray[np.float64],
    bool,
    tuple[InteractionMatrix, ...],
]
_MEBIBYTE = 1024**2


def _interaction_workspace_bytes(config: Propagation) -> int:
    """Return the bounded PES-contraction scratch target."""
    return max(1, int(config.memory_mb * _MEBIBYTE) // 4)


def _correction_workspace_bytes(config: Propagation) -> int:
    """Return the resident LDMD-correction target."""
    return max(1, min(256 * _MEBIBYTE, int(config.memory_mb * _MEBIBYTE) // 4))


@partial(jax.jit, donate_argnums=(0,))
def _interaction_to_W_device(
    interactions: jax.Array,
    radial_points: jax.Array,
    E_int: jax.Array,
    Umat: jax.Array,
    reduced_mass: float,
) -> jax.Array:
    """Consume device interaction matrices and return energy-independent W."""
    W_points = 2.0 * reduced_mass * interactions + Umat[None, :, :] / radial_points[:, None, None] ** 2
    diagonal = jnp.diag_indices(interactions.shape[-1])
    return W_points.at[:, diagonal[0], diagonal[1]].add(2.0 * reduced_mass * E_int[None, :])


def _interaction_to_W_host(
    interactions: NDArray[np.float64] | NDArray[np.complex128],
    radial_points: NDArray[np.float64],
    E_int: NDArray[np.float64],
    Umat: NDArray[np.float64],
    reduced_mass: float,
) -> NDArray[np.float64] | NDArray[np.complex128]:
    """Reuse a writable host interaction batch as energy-independent W."""
    W_points = np.asarray(interactions)
    if not W_points.flags.writeable or not W_points.flags.owndata:
        W_points = W_points.copy()
    W_points *= 2.0 * reduced_mass
    W_points += Umat[None, :, :] / radial_points[:, None, None] ** 2
    diagonal = np.diag_indices(W_points.shape[-1])
    W_points[:, diagonal[0], diagonal[1]] += 2.0 * reduced_mass * E_int[None, :]
    return W_points


# ----------------------------------------------------------------------------------------
def _evaluate_interaction_windows(
    windows: Iterator[RadialWindow],
    interaction_provider: InteractionProvider,
    blocks: tuple[tuple[int, ...], ...],
    device: JaxDevice,
    *,
    prefetch: bool,
) -> Iterator[InteractionWindow]:
    """Evaluate radial interactions sequentially or with one-window lookahead.

    GPU propagation uses a single background thread to prepare and contract the
    next radial window while the current log-derivative propagation is in
    flight. CPU propagation remains sequential to avoid competing with its own
    JAX and BLAS threads.

    Inputs:
        windows: Iterator[RadialWindow] - memory-bounded radial windows
        interaction_provider: InteractionProvider - PES and contraction callback
        blocks: tuple[tuple[int, ...], ...] - channel positions for each block
        device: JaxDevice - selected contraction and propagation device
        prefetch: bool - whether to evaluate one future window concurrently

    Yields:
        window: tuple[RadialSector, ...] - current propagation sectors
        radial_points: NDArray[np.float64] - all start, midpoint, and end points
        new_points: NDArray[np.float64] - points requiring new PES evaluation
        reuse_endpoint: bool - whether the first interaction is cached
        interactions: tuple[InteractionMatrix, ...] - new matrices per block
    """
    try:
        current_window, current_points = next(windows)
    except StopIteration:
        return

    current_reuse = False
    current_new_points = current_points
    current_interactions = interaction_provider(current_new_points, blocks, device)
    if not prefetch:
        yield current_window, current_points, current_new_points, current_reuse, current_interactions
        previous_R = float(current_points[-1])
        for current_window, current_points in windows:
            current_reuse = np.isclose(current_points[0], previous_R, rtol=0.0, atol=1.0e-12)
            current_new_points = current_points[1:] if current_reuse else current_points
            current_interactions = interaction_provider(current_new_points, blocks, device)
            yield current_window, current_points, current_new_points, current_reuse, current_interactions
            previous_R = float(current_points[-1])
        return

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pyticc-pes-prefetch") as executor:
        while True:
            try:
                next_window, next_points = next(windows)
            except StopIteration:
                yield current_window, current_points, current_new_points, current_reuse, current_interactions
                return

            next_reuse = np.isclose(next_points[0], current_points[-1], rtol=0.0, atol=1.0e-12)
            next_new_points = next_points[1:] if next_reuse else next_points
            next_interactions = executor.submit(interaction_provider, next_new_points, blocks, device)
            yield current_window, current_points, current_new_points, current_reuse, current_interactions
            current_window = next_window
            current_points = next_points
            current_new_points = next_new_points
            current_reuse = next_reuse
            current_interactions = next_interactions.result()


# ----------------------------------------------------------------------------------------
def propagate(
    hamiltonian: ScattHamiltonian,
    Etot: EnergyInput,
    radial_sectors: Sequence[RadialSector],
    config: Propagation,
) -> jax.Array:
    r"""
    Propagate one exact scattering Hamiltonian to the final radial boundary.

    Formula:
        In the Hamiltonian's channel representation,

        W(R;E_tot)
          = U/R^2
            + 2 mu_R [V(R)+diag(E_int-E_tot)].

        U is supplied by ScattHamiltonian and is therefore the BF Coriolis
        matrix for a field-free basis or diag[l(l+1)] for an Electric-SF basis.

    Inputs:
        hamiltonian: ScattHamiltonian - projected channel Hamiltonian
        Etot: EnergyInput - total energies in atomic units
        radial_sectors: Sequence[RadialSector] - ordered propagation sectors
        config: Propagation - boundary condition, memory limit, logging, and
            device settings

    Returns:
        Y_final: jax.Array - final log-derivative matrices in the propagated
            channel representation
    """
    energies = get_Etot(Etot)
    indices = tuple(range(hamiltonian.basis.n_channel))
    workspace_bytes = _interaction_workspace_bytes(config)

    def interaction_provider(
        radial_points: NDArray[np.float64], blocks: tuple[tuple[int, ...], ...], device: JaxDevice
    ) -> tuple[InteractionMatrix, ...]:
        """Evaluate the complete exact interaction matrix at new R points."""
        return hamiltonian.V_blocks(radial_points, blocks, device, workspace_bytes=workspace_bytes)

    return _propagate_blocks(
        (indices,),
        (hamiltonian.E_int,),
        (hamiltonian.U,),
        interaction_provider,
        energies,
        hamiltonian.reduced_mass,
        radial_sectors,
        config,
        hamiltonian.potential_grid_size,
        matrix_itemsize=hamiltonian.interaction_itemsize,
        adiabatic_boundary=(
            config.inelastic_boundary == "adiabatic"
            or (config.inelastic_boundary == "auto" and isinstance(hamiltonian.basis, FSElectricChannelBasis))
        ),
    )[0]


# ----------------------------------------------------------------------------------------
def _propagate_blocks(
    blocks: tuple[tuple[int, ...], ...],
    E_int_blocks: tuple[NDArray[np.float64], ...],
    Umat_blocks: tuple[NDArray[np.float64], ...],
    interaction_provider: InteractionProvider,
    energies: NDArray[np.float64],
    reduced_mass: float,
    radial_sectors: Sequence[RadialSector],
    config: Propagation,
    potential_grid_size: int,
    *,
    matrix_itemsize: int = 8,
    adiabatic_boundary: bool = False,
) -> tuple[jax.Array, ...]:
    """
    Propagate prepared channel blocks through shared radial windows.

    The provider evaluates only new radial points. The interaction matrix at each
    window boundary is retained and reused by the next window. All blocks therefore
    share the same radial traversal while keeping independent log derivatives.

    Inputs:
        blocks: tuple[tuple[int, ...], ...] - complete-basis positions for each
            channel block
        E_int_blocks: tuple[NDArray[np.float64], ...] - channel thresholds for
            every block
        Umat_blocks: tuple[NDArray[np.float64], ...] - dimensionless
            centrifugal matrix for every block
        interaction_provider: InteractionProvider - maps new radial points with
            shape (n_new_R,) and channel blocks to one interaction batch per block;
            each batch has shape (n_new_R, n_channel_block, n_channel_block)
        energies: NDArray[np.float64] - total energies, shape (n_energy,)
        reduced_mass: float - collision reduced mass in atomic units
        radial_sectors: Sequence[RadialSector] - ordered propagation sectors
        config: Propagation - boundary condition, memory limit, logging, and
            device settings
        potential_grid_size: int - internal PES grid points per R used by the
            memory estimator

    Returns:
        Y_blocks: tuple[jax.Array, ...] - final log derivatives; each array has
            shape (n_energy, n_channel_block, n_channel_block)
    """
    selected_device = resolve_device(config.device)
    if not blocks or any(not indices for indices in blocks):
        message = "At least one non-empty channel block is required for propagation"
        logger.error(message)
        raise ValueError(message)

    block_sizes = tuple(len(indices) for indices in blocks)
    resident_elements = sum(size**2 for size in block_sizes)
    correction_workspace_bytes = _correction_workspace_bytes(config)
    state_itemsize = max(np.dtype(np.complex128 if config.mode == "capture" else np.float64).itemsize, matrix_itemsize)
    planned_window_size = radial_window_size(
        len(radial_sectors),
        n_grid=potential_grid_size,
        n_channel=max(block_sizes),
        n_energy=energies.size,
        memory_limit_mb=config.memory_mb,
        state_matrix_elements=resident_elements,
        matrix_elements_per_point=resident_elements,
        state_itemsize=state_itemsize,
        matrix_itemsize=matrix_itemsize,
    )
    windows = iter_radial_windows(
        radial_sectors,
        n_grid=potential_grid_size,
        n_channel=max(block_sizes),
        n_energy=energies.size,
        memory_limit_mb=config.memory_mb,
        state_matrix_elements=resident_elements,
        matrix_elements_per_point=resident_elements,
        state_itemsize=state_itemsize,
        matrix_itemsize=matrix_itemsize,
    )
    n_sector = len(radial_sectors)
    progress_interval = max(1, ceil(n_sector / 10))
    next_progress = progress_interval
    completed_sectors = 0
    propagation_start = perf_counter()
    memory_constrained = planned_window_size < min(len(radial_sectors), 64)
    prefetch_interactions = selected_device.device.platform == "gpu" and not memory_constrained
    logger.info(f"Propagation device: {selected_device.label}, x64={jax.config.read('jax_enable_x64')}")
    if config.print_verbose:
        logger.info(
            f"Propagation started: blocks={len(blocks)}, sectors={n_sector}, channels={max(block_sizes)}, "
            f"energies={energies.size}, radial_window={planned_window_size}, pes_prefetch={prefetch_interactions}"
        )

    Y_states: list[jax.Array | None] = [None] * len(blocks)
    cached_R: float | None = None
    cached_W: list[InteractionMatrix | None] = [None] * len(blocks)
    gpu_interactions = selected_device.device.platform == "gpu"
    device_E_int = tuple(jax.device_put(values, selected_device.device) for values in E_int_blocks) if gpu_interactions else ()
    device_Umat = tuple(jax.device_put(values, selected_device.device) for values in Umat_blocks) if gpu_interactions else ()

    interaction_windows = _evaluate_interaction_windows(
        windows,
        interaction_provider,
        blocks,
        selected_device.device,
        prefetch=prefetch_interactions,
    )
    for window_index, (window, radial_points, new_points, reuse_endpoint, new_interactions) in enumerate(interaction_windows):
        if len(new_interactions) != len(blocks):
            message = f"Interaction provider returned {len(new_interactions)} blocks, but expected {len(blocks)}"
            logger.error(message)
            raise ValueError(message)

        sector_half_steps = np.asarray([sector.radial_half_step for sector in window], dtype=np.float64)
        for block_index, (E_int, Umat, new_interaction) in enumerate(zip(E_int_blocks, Umat_blocks, new_interactions, strict=True)):
            n_channel = block_sizes[block_index]
            expected_shape = (new_points.size, n_channel, n_channel)
            if new_interaction.shape != expected_shape:
                message = f"Interaction block {block_index} has shape {new_interaction.shape}, but expected {expected_shape}"
                logger.error(message)
                raise ValueError(message)

            if isinstance(new_interaction, jax.Array):
                new_W = _interaction_to_W_device(
                    new_interaction,
                    jax.device_put(new_points, selected_device.device),
                    device_E_int[block_index],
                    device_Umat[block_index],
                    reduced_mass,
                )
            else:
                new_W = _interaction_to_W_host(new_interaction, new_points, E_int, Umat, reduced_mass)
            W_points = _window_points(new_W, cached_W[block_index] if reuse_endpoint else None, selected_device.device)
            del new_W
            cached_W[block_index] = W_points[-1].copy()
            Y_states[block_index] = _advance_window(
                Y_states[block_index],
                W_points,
                energies,
                reduced_mass,
                sector_half_steps,
                selected_device.device,
                config,
                adiabatic_boundary,
                correction_workspace_bytes,
            )
            del W_points
        del new_interactions

        cached_R = float(radial_points[-1])
        if memory_constrained:
            for Y_state in Y_states:
                if Y_state is not None:
                    Y_state.block_until_ready()
        completed_sectors += len(window)
        if config.print_verbose and (completed_sectors == n_sector or completed_sectors >= next_progress):
            for Y_state in Y_states:
                if Y_state is not None:
                    Y_state.block_until_ready()
            logger.info(
                f"Propagation: {completed_sectors}/{n_sector} sectors, R={cached_R:.6f} bohr, wall={perf_counter() - propagation_start:.3f} s"
            )
            while next_progress <= completed_sectors:
                next_progress += progress_interval
        logger.trace(f"Completed radial window {window_index + 1}")

    if any(Y_state is None for Y_state in Y_states):
        message = "Propagation produced no radial windows"
        logger.error(message)
        raise RuntimeError(message)
    return tuple(Y_state for Y_state in Y_states if Y_state is not None)


# ----------------------------------------------------------------------------------------
def propagate_blocks(
    hamiltonian: ScattHamiltonian,
    channel_blocks: Sequence[Sequence[int]],
    Etot: EnergyInput,
    radial_sectors: Sequence[RadialSector],
    config: Propagation,
) -> tuple[jax.Array, ...]:
    r"""
    Propagate one or more field-free BF channel blocks.

    Formula:
        For block b,

        W_b(R;E_tot)
          = U_b^BF/R^2
            + 2 mu_R [V_b(R)+diag(E_int,b-E_tot)].

    Inputs:
        hamiltonian: ScattHamiltonian - projected field-free Hamiltonian
        channel_blocks: Sequence[Sequence[int]] - complete-basis positions for
            each propagation block
        Etot: EnergyInput - total energies in atomic units
        radial_sectors: Sequence[RadialSector] - ordered propagation sectors
        config: Propagation - boundary condition and runtime settings

    Returns:
        Y_blocks: tuple[jax.Array, ...] - final BF log derivatives, one array
            per block
    """
    if not isinstance(hamiltonian.basis, ChannelBasis | SpinChannelBasis):
        message = "Block propagation requires a field-free BF channel basis"
        logger.error(message)
        raise TypeError(message)
    basis = hamiltonian.basis
    energies = get_Etot(Etot)
    blocks = tuple(tuple(indices) for indices in channel_blocks)
    E_int_blocks = tuple(basis.E_int[np.asarray(indices, dtype=np.int64)] for indices in blocks)
    Umat_blocks = tuple(hamiltonian.centrifugal(indices) for indices in blocks)
    workspace_bytes = _interaction_workspace_bytes(config)
    return _propagate_blocks(
        blocks,
        E_int_blocks,
        Umat_blocks,
        lambda radial_points, selected_blocks, device: hamiltonian.V_blocks(
            radial_points,
            selected_blocks,
            device,
            workspace_bytes=workspace_bytes,
        ),
        energies,
        hamiltonian.reduced_mass,
        radial_sectors,
        config,
        hamiltonian.potential_grid_size,
        matrix_itemsize=hamiltonian.interaction_itemsize,
        adiabatic_boundary=config.inelastic_boundary == "adiabatic",
    )


# ----------------------------------------------------------------------------------------


def _window_points(new: InteractionMatrix, previous: InteractionMatrix | None, device: JaxDevice) -> InteractionMatrix:
    """Prepend the last W matrix only when adjacent windows share a radial endpoint."""
    if previous is None:
        return new
    if isinstance(new, jax.Array):
        return jnp.concatenate((jax.device_put(previous, device)[None], new), axis=0)
    return np.concatenate((np.asarray(previous)[None], new), axis=0)


def _advance_window(
    state: InteractionMatrix | None,
    points: InteractionMatrix,
    energies: NDArray[np.float64],
    reduced_mass: float,
    steps: NDArray[np.float64],
    device: JaxDevice,
    config: Propagation,
    adiabatic: bool,
    workspace_bytes: int,
) -> jax.Array:
    """Initialize or resume the energy batch and advance it through one radial window."""
    if state is None:
        state = initialize_logD_energies(
            jax.device_put(points[0], device), jax.device_put(energies, device), reduced_mass, mode=config.mode, adiabatic=adiabatic
        )
    elif not isinstance(state, jax.Array):
        state = jax.device_put(state, device)
    return propagate_logD_points(state, energies, reduced_mass, steps, points, device=device, workspace_bytes=workspace_bytes)
