"""Field-strength scans with shared field-free data, BF V^K, and SF V_c projections."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import ceil
from numbers import Integral
from pathlib import Path
from time import perf_counter, process_time
from typing import Literal, cast, overload

import jax
import jax.numpy as jnp
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import gauss_legendre_dvr
from pyticc.basis.monomer.diatom_electric_fs import build_DiatomFSElectricBasis, prepare_dipole_operator
from pyticc.constants import ElectricFieldUnit, electric_field_to_au
from pyticc.electric import ElectricResponseTable, ElectronicElectricResponseTable, load_response_csv
from pyticc.energy import EnergyInput, get_Etot
from pyticc.match.finalize import finalize_scattering
from pyticc.matrix.centrifugal import get_Umat_ElectricSF
from pyticc.matrix.interaction.projection import interaction_workspace
from pyticc.matrix.interaction.spin_kernels import contract_spin_vbasis_by_K_device, device_spin_vbasis_by_K
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import SpinResolvedPES, as_spin_resolved_pes
from pyticc.propagation.config import Propagation
from pyticc.propagation.device import resolve_device
from pyticc.propagation.grid import iter_radial_windows, radial_window_size
from pyticc.propagation.logd import initialize_logD_energies, propagate_logD_points
from pyticc.propagation.runner import (
    _MEBIBYTE,
    _correction_workspace_bytes,
    _interaction_to_W_device,
    _interaction_to_W_host,
    _interaction_workspace_bytes,
)
from pyticc.result import ScatteringResult, Timing
from pyticc.scattering.energy_transfer.diatom_diatom_electric import (
    ElectricBFVBasis,
    contract_electric_bf_vk,
    electric_vbasis_grid_metrics,
    prepare_electric_bf_vbasis,
    resolve_electric_quadrature,
)
from pyticc.scattering.potential import CompressionMode, PotentialGrid, StoragePath, prepare_potential
from pyticc.spin.electric_channel import FSElectricChannelBasis
from pyticc.spin.electric_transform import (
    SharedCoupledPlan,
    assemble_dressed_from_coupled,
    assemble_dressed_from_coupled_device,
    assemble_shared_coupled_blocks,
    assemble_shared_coupled_blocks_device,
    build_electric_transform,
    build_shared_coupled_plan,
    device_shared_coupled_plan,
)
from pyticc.spin.monomer import SpinMonomerBasis
from pyticc.system import ChannelSpec, ScattSystem, build_ScattSystem

IncidentChannelSelector = int | Callable[[FSElectricChannelBasis], int]
ScanEnergyMode = Literal["total", "collision"]


@dataclass(frozen=True)
class FieldScanPoint:
    """One field strength, its energy reference, and its complete scattering result."""

    strength_au: float
    energy_zero: float
    result: ScatteringResult
    energies: NDArray[np.float64] = None  # type: ignore[assignment]
    incident_channel: int | None = None
    incident_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.energies is None:
            object.__setattr__(self, "energies", self.result.Etot)


@dataclass(frozen=True)
class FieldScanResult(Sequence[FieldScanPoint]):
    """Field-scan output preserving the requested strength and energy order."""

    strengths_au: tuple[float, ...]
    energies: NDArray[np.float64]
    points: tuple[FieldScanPoint, ...]
    bf_contractions: int
    potential_grid_size: int
    peak_memory_mb: float = 0.0
    energy_mode: ScanEnergyMode = "total"
    timing: Timing | None = None

    @property
    def results(self) -> tuple[ScatteringResult, ...]:
        """Return one scattering result per field strength."""
        return tuple(point.result for point in self.points)

    @property
    def energy_zeros(self) -> NDArray[np.float64]:
        """Return each field's final scattering energy zero in atomic units."""
        return np.asarray([point.energy_zero for point in self.points], dtype=np.float64)

    def __len__(self) -> int:
        return len(self.points)

    @overload
    def __getitem__(self, index: int) -> FieldScanPoint: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[FieldScanPoint, ...]: ...

    def __getitem__(self, index: int | slice) -> FieldScanPoint | tuple[FieldScanPoint, ...]:
        return self.points[index]


def _load_response(
    response: ElectricResponseTable | ElectronicElectricResponseTable | str | Path | None,
) -> ElectricResponseTable | ElectronicElectricResponseTable | None:
    return load_response_csv(response) if isinstance(response, str | Path) else response


def _empty_scattering_result(
    basis: FSElectricChannelBasis,
    energies: NDArray[np.float64],
    propagation: Propagation,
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
        timing=Timing(wall_seconds=0.0, cpu_seconds=0.0),
    )


def _array_nbytes(obj: object) -> int:
    if obj is None:
        return 0
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, jax.Array):
        return int(obj.size * obj.dtype.itemsize)
    if isinstance(obj, dict):
        return sum(_array_nbytes(v) for v in obj.values())
    if isinstance(obj, tuple | list):
        return sum(_array_nbytes(v) for v in obj)
    return 0


def _resolve_incident_channel(selector: IncidentChannelSelector, basis: FSElectricChannelBasis) -> int:
    raw = selector(basis) if callable(selector) else selector
    if isinstance(raw, bool) or not isinstance(raw, Integral):
        raise ValueError(f"incident_channel must resolve to an integer channel index, got {raw!r}")
    index = int(raw)
    if index < 0 or index >= basis.n_channel:
        raise IndexError(f"incident_channel={index} is out of range for {basis.n_channel} channels")
    return index


def _validate_scan_grid(
    grid: PotentialGrid,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    orders: tuple[int | None, int | None, int | None],
) -> None:
    if grid.boundaries != tuple(boundaries) or grid.half_steps != tuple(half_steps):
        raise ValueError("Scan potential grid does not match the requested radial boundaries or half-steps")
    axes = (("cos_theta_X", "theta_X", -1.0, 1.0), ("cos_theta_Y", "theta_Y", -1.0, 1.0), ("phi", "phi", 0.0, np.pi))
    for (coordinate, axis, lower, upper), order in zip(axes, orders, strict=True):
        if order is None:
            continue
        nodes, weights = gauss_legendre_dvr(lower, upper, order)
        for cached, expected in ((grid.coordinate(coordinate), nodes), (grid.weight(axis), weights)):
            if cached.shape != expected.shape or not np.allclose(cached, expected, rtol=0.0, atol=1e-14):
                raise ValueError(f"Scan potential grid does not match the requested {axis} quadrature")


def _propagate_field_batch(
    active_field_indices: list[int],
    channels: list[FSElectricChannelBasis],
    per_field_energies: list[NDArray[np.float64]],
    potential_grid: PotentialGrid,
    bf_vbasis: ElectricBFVBasis,
    shared_plan: SharedCoupledPlan,
    propagation_config: Propagation,
    device: JaxDevice,
    device_kernels: bool,
    reduced_mass: float,
    grid_size: int,
    interaction_itemsize: int,
    state_itemsize: int,
    state_bytes: list[int],
    vk_elements: int,
) -> tuple[dict[int, ScatteringResult], int, int]:
    dev = device
    adiabatic_boundary = propagation_config.inelastic_boundary in ("adiabatic", "auto")

    n_active = len(active_field_indices)
    max_channel = max(channels[idx].n_channel for idx in active_field_indices)
    max_energies = max(per_field_energies[idx].size for idx in active_field_indices)
    workspace_bytes = _interaction_workspace_bytes(propagation_config)
    correction_workspace_bytes = _correction_workspace_bytes(propagation_config)
    matrix_elements_per_point = max(max_channel**2, shared_plan.vc_elements_per_point, vk_elements)
    # The radial planner already reserves workspace for the largest active field.
    extra_state_bytes = sum(state_bytes) - max(state_bytes)
    radial_budget_mb = max(1 / _MEBIBYTE, propagation_config.memory_mb - extra_state_bytes / _MEBIBYTE)
    grid_doubles = grid_size * interaction_itemsize // np.dtype(np.float64).itemsize

    radial_sectors = potential_grid.sectors
    planned_window = radial_window_size(
        len(radial_sectors),
        n_grid=grid_doubles,
        n_channel=max_channel,
        n_energy=max_energies,
        memory_limit_mb=radial_budget_mb,
        state_matrix_elements=max_channel**2,
        matrix_elements_per_point=matrix_elements_per_point,
        state_itemsize=state_itemsize,
        matrix_itemsize=interaction_itemsize,
    )
    windows = iter_radial_windows(
        radial_sectors,
        n_grid=grid_doubles,
        n_channel=max_channel,
        n_energy=max_energies,
        memory_limit_mb=radial_budget_mb,
        state_matrix_elements=max_channel**2,
        matrix_elements_per_point=matrix_elements_per_point,
        state_itemsize=state_itemsize,
        matrix_itemsize=interaction_itemsize,
    )

    # Offload inactive fields' single-slice Y_states to host RAM if total exceeds 1/3 of budget.
    total_state_bytes = sum(state_bytes)
    budget_limit_bytes = max(1, int(propagation_config.memory_mb * _MEBIBYTE))
    offload_states = device_kernels and total_state_bytes > budget_limit_bytes // 3

    E_int_list = [channels[idx].E_int for idx in active_field_indices]
    Umat_list = [get_Umat_ElectricSF(channels[idx]) for idx in active_field_indices]
    dev_E_int = tuple(jax.device_put(arr, dev) for arr in E_int_list) if device_kernels else ()
    dev_Umat = tuple(jax.device_put(arr, dev) for arr in Umat_list) if device_kernels else ()
    dev_energies = tuple(jax.device_put(per_field_energies[idx], dev) for idx in active_field_indices)

    vbasis_handle = device_spin_vbasis_by_K(bf_vbasis.vbasis, bf_vbasis.k_slices, dev) if device_kernels else None
    plan_device = device_shared_coupled_plan(shared_plan, bf_vbasis.a_indices_by_K, dev) if device_kernels else None

    Y_states: list[jax.Array | NDArray[np.float64] | NDArray[np.complex128] | None] = [None] * n_active
    cached_W: list[jax.Array | NDArray[np.float64] | NDArray[np.complex128] | None] = [None] * n_active

    n_sector = len(radial_sectors)
    progress_interval = max(1, ceil(n_sector / 10))
    next_progress = progress_interval
    completed_sectors = 0
    memory_constrained = planned_window < min(n_sector, 64)
    prop_start = perf_counter()

    logger.info(
        "Field scan batch started: fields={}, max_channels={}, energies={}, device={}, device_kernels={}, radial_window={}",
        n_active,
        max_channel,
        max_energies,
        f"{dev.platform}:{dev.id}",
        device_kernels,
        planned_window,
    )

    contractions = 0
    previous_R: float | None = None
    peak_bytes = 0

    with interaction_workspace(workspace_bytes):
        for window, radial_points in windows:
            reuse_endpoint = previous_R is not None and bool(np.isclose(radial_points[0], previous_R, rtol=0.0, atol=1.0e-12))
            new_points = radial_points[1:] if reuse_endpoint else radial_points
            sector_half_steps = np.asarray([sector.radial_half_step for sector in window], dtype=np.float64)

            if device_kernels:
                assert vbasis_handle is not None and plan_device is not None
                raw_dev = cast(
                    NDArray[np.float64] | NDArray[np.complex128] | jax.Array,
                    potential_grid.take_device(new_points, dev),
                )
                raw_bytes = _array_nbytes(raw_dev)
                vk_dev = contract_spin_vbasis_by_K_device(bf_vbasis.vbasis, vbasis_handle, raw_dev, dev)
                del raw_dev
                vk_bytes = _array_nbytes(vk_dev)
                vc_dev = assemble_shared_coupled_blocks_device(plan_device, vk_dev)
                del vk_dev
                vc_bytes = _array_nbytes(vc_dev)
                contractions += 1
                new_points_dev = jax.device_put(new_points, dev)
                peak_bytes = max(peak_bytes, total_state_bytes + vk_bytes + max(raw_bytes, vc_bytes))

                for a_idx in range(n_active):
                    orig_idx = active_field_indices[a_idx]
                    field_energies = per_field_energies[orig_idx]
                    vd_new = assemble_dressed_from_coupled_device(plan_device.fields[a_idx], vc_dev, dev)
                    new_W = _interaction_to_W_device(vd_new, new_points_dev, dev_E_int[a_idx], dev_Umat[a_idx], reduced_mass)
                    previous_W = cached_W[a_idx]
                    if reuse_endpoint and previous_W is not None:
                        prev_w_dev = previous_W if isinstance(previous_W, jax.Array) else jax.device_put(previous_W, dev)
                        W_points = jnp.concatenate((prev_w_dev[None, :, :], new_W), axis=0)
                        del new_W
                    else:
                        W_points = new_W
                    last_W = W_points[-1].copy()
                    cached_W[a_idx] = np.asarray(last_W) if offload_states else last_W

                    Y_cur_raw = Y_states[a_idx]
                    if Y_cur_raw is None:
                        Y_cur = initialize_logD_energies(
                            W_points[0],
                            dev_energies[a_idx],
                            reduced_mass,
                            mode=propagation_config.mode,
                            adiabatic=adiabatic_boundary,
                        )
                    elif isinstance(Y_cur_raw, jax.Array):
                        Y_cur = Y_cur_raw
                    else:
                        Y_cur = jax.device_put(Y_cur_raw, dev)

                    peak_bytes = max(peak_bytes, total_state_bytes + vc_bytes + _array_nbytes(W_points))
                    Y_next = propagate_logD_points(
                        Y_cur,
                        field_energies,
                        reduced_mass,
                        sector_half_steps,
                        W_points,
                        device=dev,
                        workspace_bytes=correction_workspace_bytes,
                    )
                    del W_points
                    if offload_states:
                        Y_states[a_idx] = np.asarray(Y_next)
                        del Y_next
                    else:
                        if memory_constrained:
                            Y_next.block_until_ready()
                        Y_states[a_idx] = Y_next
                del vc_dev, new_points_dev
            else:
                raw_host = np.asarray(potential_grid.take(new_points))
                raw_bytes = _array_nbytes(raw_host)
                vk_host = contract_electric_bf_vk(bf_vbasis, raw_host)
                del raw_host
                vk_bytes = _array_nbytes(vk_host.matrices)
                vc_host = assemble_shared_coupled_blocks(shared_plan, vk_host)
                del vk_host
                vc_bytes = _array_nbytes(vc_host)
                contractions += 1
                peak_bytes = max(peak_bytes, total_state_bytes + vk_bytes + max(raw_bytes, vc_bytes))

                for a_idx in range(n_active):
                    orig_idx = active_field_indices[a_idx]
                    field_energies = per_field_energies[orig_idx]
                    vd_new = assemble_dressed_from_coupled(shared_plan.fields[a_idx], vc_host)
                    new_W = _interaction_to_W_host(vd_new, new_points, E_int_list[a_idx], Umat_list[a_idx], reduced_mass)
                    previous_W = cached_W[a_idx]
                    if reuse_endpoint and previous_W is not None:
                        W_points = np.concatenate((np.asarray(previous_W)[None, :, :], new_W), axis=0)
                        del new_W
                    else:
                        W_points = new_W
                    cached_W[a_idx] = W_points[-1].copy()

                    Y_cur_raw = Y_states[a_idx]
                    if Y_cur_raw is None:
                        Y_cur = initialize_logD_energies(
                            jax.device_put(W_points[0], dev),
                            dev_energies[a_idx],
                            reduced_mass,
                            mode=propagation_config.mode,
                            adiabatic=adiabatic_boundary,
                        )
                    else:
                        Y_cur = cast(jax.Array, Y_cur_raw)

                    peak_bytes = max(peak_bytes, total_state_bytes + vc_bytes + _array_nbytes(W_points))
                    Y_next = propagate_logD_points(
                        Y_cur,
                        field_energies,
                        reduced_mass,
                        sector_half_steps,
                        W_points,
                        device=dev,
                        workspace_bytes=correction_workspace_bytes,
                    )
                    del W_points
                    if memory_constrained:
                        Y_next.block_until_ready()
                    Y_states[a_idx] = Y_next
                del vc_host

            previous_R = float(radial_points[-1])
            completed_sectors += len(window)
            if propagation_config.print_verbose and (completed_sectors == n_sector or completed_sectors >= next_progress):
                logger.info(
                    "Field scan propagation: {}/{} sectors, R={:.6f} bohr, wall={:.3f} s",
                    completed_sectors,
                    n_sector,
                    previous_R,
                    perf_counter() - prop_start,
                )
                while next_progress <= completed_sectors:
                    next_progress += progress_interval

    # Match every field's final log-derivative matrix to its S-matrix.
    final_R = radial_sectors[-1].radial_end
    results_by_field: dict[int, ScatteringResult] = {}
    for a_idx, orig_idx in enumerate(active_field_indices):
        Y_final = np.asarray(Y_states[a_idx])
        Y_states[a_idx] = None
        cached_W[a_idx] = None
        matched = finalize_scattering(
            channels[orig_idx],
            Y_final,
            per_field_energies[orig_idx],
            reduced_mass,
            final_R,
        )
        results_by_field[orig_idx] = matched

    return results_by_field, contractions, peak_bytes


def scan_fields(
    monomer_X: SpinMonomerBasis,
    monomer_Y: SpinMonomerBasis,
    response_X: ElectricResponseTable | ElectronicElectricResponseTable | str | Path | None,
    response_Y: ElectricResponseTable | ElectronicElectricResponseTable | str | Path | None,
    strengths: Sequence[float] | NDArray[np.float64],
    energies: EnergyInput,
    *,
    two_M: int,
    lmax: int,
    potential: PESWrapper | LambdaPES | SpinResolvedPES,
    reduced_mass: float,
    channel: ChannelSpec | None = None,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    n_theta_X: int | None = None,
    n_theta_Y: int | None = None,
    n_phi: int | None = None,
    processes: int = 1,
    potential_grid: PotentialGrid | None = None,
    propagation: Propagation | None = None,
    molecule_exchange: int = 0,
    reflection_symmetry: int = 0,
    electric_strength_unit: ElectricFieldUnit = "au",
    incident_channel: IncidentChannelSelector | None = None,
    storage: StoragePath = None,
    storage_memory_mb: float = 512.0,
    compression: CompressionMode = "fast",
    overwrite: bool = False,
    reuse: bool = True,
    _use_device_kernels: bool | None = None,
) -> FieldScanResult:
    r"""
    Scan electric-field strengths with window-major shared BF V^K and SF V_c contraction.

    Field-free monomers, response interpolation, fixed-m permanent-dipole Stark
    matrices, raw five-dimensional PES grids, union BF V^K projections, and
    field-independent (two_J, parity) V_c blocks are shared within each field
    batch and radial window. If the propagation budget cannot keep all fields
    active together, the radial windows are repeated for smaller field batches.
    The budget and peak-workspace estimate cover radial arrays and active states.
    Prepared bases, JAX runtime memory, and completed results are outside this
    estimate. At least one field and one radial sector are processed at a time.

    Inputs:
        monomer_X, monomer_Y: SpinMonomerBasis - field-free fine-structure diatoms
        response_X, response_Y: response table or CSV path for each monomer
        strengths: sequence - signed field strengths in the selected unit
        energies: EnergyInput - total energies in atomic units (relative to each
            field's ground zero), or collision energies above ``incident_channel``
            when ``incident_channel`` is provided
        two_M: int - conserved doubled total SF projection
        lmax: int - largest end-over-end angular momentum
        potential: PESWrapper | LambdaPES | SpinResolvedPES - interaction PES
        reduced_mass: float - collision reduced mass in atomic units
        channel: ChannelSpec | None - threshold selections
        boundaries: Sequence[float] - radial interval boundaries in bohr
        half_steps: Sequence[float] - radial propagation half-steps in bohr
        n_theta_X, n_theta_Y, n_phi: int | None - requested PES quadrature orders.
            Omitted orders use the supplied grid's values or default to 15, 15,
            and 12 for a prepared or automatically reopened grid.
        processes: int - PES evaluation worker count
        potential_grid: PotentialGrid | None - optional shared raw PES grid
            (AB+CD_electric or field-free SPIN_RESOLVED)
        propagation: Propagation | None - propagation settings
        molecule_exchange: int - identical-monomer exchange eigenvalue, or zero
        reflection_symmetry: int - M=0 reflection eigenvalue (+1/-1), or zero
        electric_strength_unit: ElectricFieldUnit - au or kV/cm
        incident_channel: int | Callable[[FSElectricChannelBasis], int] | None -
            optional incident channel selector; when given, ``energies`` are
            treated as collision energies above that channel's threshold at each
            field strength and converted to per-field total energies
        storage, storage_memory_mb, compression, overwrite: forwarded to
            ``prepare_potential`` when ``potential_grid`` is None

    Returns:
        scan: FieldScanResult - one complete result per requested field strength
    """
    wall_start = perf_counter()
    cpu_start = process_time()
    if not isinstance(monomer_X, SpinMonomerBasis) or not isinstance(monomer_Y, SpinMonomerBasis):
        raise TypeError("scan_fields requires two SpinMonomerBasis monomers")
    if not monomer_X.is_diatom or not monomer_Y.is_diatom:
        raise TypeError("scan_fields currently supports diatom-diatom systems")
    if monomer_X.nuclear is not None or monomer_Y.nuclear is not None:
        raise ValueError("AB+CD_electric currently requires nuclear spin to be omitted")
    if not np.isfinite(reduced_mass) or reduced_mass <= 0.0:
        raise ValueError("scan_fields requires a positive finite collision reduced mass")

    strengths_au = tuple(float(electric_field_to_au(value, electric_strength_unit)) for value in strengths)
    if not strengths_au:
        raise ValueError("At least one field strength is required")
    channel_spec = ChannelSpec() if channel is None else channel
    propagation_config = Propagation() if propagation is None else propagation
    requested_energies = get_Etot(energies)
    energy_mode: ScanEnergyMode = "collision" if incident_channel is not None else "total"
    if incident_channel is not None and np.any(requested_energies <= 0.0):
        raise ValueError("Collision energies must be strictly positive for the incident channel to be open")
    requested_orders = (n_theta_X, n_theta_Y, n_phi)
    if potential_grid is not None:
        _validate_scan_grid(potential_grid, boundaries, half_steps, requested_orders)

    response_X_table = _load_response(response_X)
    response_Y_table = _load_response(response_Y)
    op_X = prepare_dipole_operator(monomer_X, response_X_table)
    if molecule_exchange:
        if monomer_X is not monomer_Y:
            raise ValueError("molecule_exchange requires the same field-free monomer object for X and Y")
        if response_X_table is not response_Y_table:
            op_Y_check = prepare_dipole_operator(monomer_Y, response_Y_table)
            if not np.allclose(op_X.unit_dipoles, op_Y_check.unit_dipoles, rtol=1e-12, atol=1e-15):
                raise ValueError("molecule_exchange requires identical electric response tables for monomer_X and monomer_Y")
        op_Y = op_X
    elif monomer_X is monomer_Y and response_X_table is response_Y_table:
        op_Y = op_X
    else:
        op_Y = prepare_dipole_operator(monomer_Y, response_Y_table)

    resolved = as_spin_resolved_pes(potential, monomer_X, monomer_Y) if isinstance(potential, LambdaPES) else potential

    systems: list[ScattSystem] = []
    channels: list[FSElectricChannelBasis] = []
    per_field_energies: list[NDArray[np.float64]] = []
    per_field_incident: list[int | None] = []
    per_field_threshold: list[float | None] = []
    for strength in strengths_au:
        if molecule_exchange:
            dressed = build_DiatomFSElectricBasis(monomer_X, electric_strength=strength, dipole_operator=op_X)
            dressed_X = dressed_Y = dressed
        elif op_X is op_Y:
            dressed = build_DiatomFSElectricBasis(monomer_X, electric_strength=strength, dipole_operator=op_X)
            dressed_X = dressed_Y = dressed
        else:
            dressed_X = build_DiatomFSElectricBasis(monomer_X, electric_strength=strength, dipole_operator=op_X)
            dressed_Y = build_DiatomFSElectricBasis(monomer_Y, electric_strength=strength, dipole_operator=op_Y)

        system = build_ScattSystem(
            dressed_X,
            dressed_Y,
            two_M=two_M,
            lmax=lmax,
            channel=channel_spec,
            potential=resolved,
            reduced_mass=reduced_mass,
            molecule_exchange=molecule_exchange,
            reflection_symmetry=reflection_symmetry,
        )
        if not isinstance(system.basis, FSElectricChannelBasis):
            raise TypeError("scan_fields expected FSElectricChannelBasis from build_ScattSystem")
        basis = system.basis
        if basis.n_channel == 0 and not (basis.molecule_exchange or basis.reflection_symmetry):
            raise ValueError(f"AB+CD_electric requires at least one retained channel at field {strength:g} a.u.")
        systems.append(system)
        channels.append(basis)

        if incident_channel is None:
            per_field_energies.append(requested_energies)
            per_field_incident.append(None)
            per_field_threshold.append(None)
        elif basis.n_channel == 0:
            raise ValueError(f"No incident channel is available in the empty symmetry block at field {strength:g} a.u.")
        else:
            ch_idx = _resolve_incident_channel(incident_channel, basis)
            threshold = float(basis.E_int[ch_idx])
            total_energies = get_Etot(threshold + requested_energies)
            if np.any(total_energies <= threshold):
                raise ValueError(f"Collision energy is too small to open the incident channel at field {strength:g} a.u.")
            per_field_energies.append(total_energies)
            per_field_incident.append(ch_idx)
            per_field_threshold.append(threshold)

    active_field_indices = [idx for idx, basis in enumerate(channels) if basis.n_channel > 0]
    if not active_field_indices:
        empty_points = tuple(
            FieldScanPoint(
                strength_au=strength,
                energy_zero=float(basis.energy_zero),
                energies=field_energies,
                result=_empty_scattering_result(basis, field_energies, propagation_config),
                incident_channel=inc_ch,
                incident_threshold=inc_th,
            )
            for strength, basis, field_energies, inc_ch, inc_th in zip(
                strengths_au, channels, per_field_energies, per_field_incident, per_field_threshold, strict=True
            )
        )
        total_timing = Timing(wall_seconds=perf_counter() - wall_start, cpu_seconds=process_time() - cpu_start)
        return FieldScanResult(
            strengths_au=strengths_au,
            energies=requested_energies,
            points=empty_points,
            bf_contractions=0,
            potential_grid_size=0,
            peak_memory_mb=0.0,
            energy_mode=energy_mode,
            timing=total_timing,
        )

    if potential_grid is None:
        theta_X = 15 if n_theta_X is None else n_theta_X
        theta_Y = 15 if n_theta_Y is None else n_theta_Y
        phi = 12 if n_phi is None else n_phi
        potential_grid = prepare_potential(
            systems[active_field_indices[0]],
            boundaries,
            half_steps,
            n_theta_X=theta_X,
            n_theta_Y=theta_Y,
            n_phi=phi,
            processes=processes,
            storage=storage,
            memory_mb=storage_memory_mb,
            compression=compression,
            overwrite=overwrite,
            reuse=reuse,
        )
        _validate_scan_grid(potential_grid, boundaries, half_steps, (theta_X, theta_Y, phi))

    quad = resolve_electric_quadrature(
        potential_grid,
        monomer_X,
        monomer_Y,
        resolved,
        molecule_exchange=molecule_exchange,
    )

    active_transforms = [build_electric_transform(monomer_X, monomer_Y, channels[idx]) for idx in active_field_indices]
    bf_vbasis = prepare_electric_bf_vbasis(active_transforms, resolved, quadrature=quad)
    shared_plan = build_shared_coupled_plan(active_transforms, bf_vbasis.a_labels)
    grid_size, interaction_itemsize = electric_vbasis_grid_metrics(bf_vbasis)

    selected_device = resolve_device(propagation_config.device)
    dev: JaxDevice = selected_device.device
    device_kernels = (dev.platform == "gpu") if _use_device_kernels is None else bool(_use_device_kernels)
    state_itemsize = max(np.dtype(np.complex128 if propagation_config.mode == "capture" else np.float64).itemsize, interaction_itemsize)
    state_bytes = [(per_field_energies[idx].size + 1) * channels[idx].n_channel ** 2 * state_itemsize for idx in active_field_indices]
    vk_elements = sum(indices.size**2 for indices in bf_vbasis.a_indices_by_K.values())
    max_field_elements = max(channels[idx].n_channel ** 2 for idx in active_field_indices)
    vc_elements = shared_plan.vc_elements_per_point
    # A one-sector window has three radial points. Reserve space for the
    # simultaneously live radial buffers before adding more resident fields.
    minimum_window_bytes = 3 * interaction_itemsize * max(grid_size + vk_elements, vk_elements + vc_elements, vc_elements + max_field_elements)
    state_capacity = max(0, int(propagation_config.memory_mb * _MEBIBYTE) - minimum_window_bytes)
    results_by_field: dict[int, ScatteringResult] = {}
    contractions = peak_bytes = 0

    start = 0
    while start < len(active_field_indices):
        stop = start + 1
        resident = state_bytes[start]
        while stop < len(active_field_indices) and resident + state_bytes[stop] <= state_capacity:
            resident += state_bytes[stop]
            stop += 1
        batch_results, batch_contractions, batch_peak = _propagate_field_batch(
            active_field_indices[start:stop],
            channels,
            per_field_energies,
            potential_grid,
            bf_vbasis,
            replace(shared_plan, fields=shared_plan.fields[start:stop]),
            propagation_config,
            dev,
            device_kernels,
            reduced_mass,
            grid_size,
            interaction_itemsize,
            state_itemsize,
            state_bytes[start:stop],
            vk_elements,
        )
        results_by_field.update(batch_results)
        contractions += batch_contractions
        peak_bytes = max(peak_bytes, batch_peak)
        start = stop

    total_timing = Timing(wall_seconds=perf_counter() - wall_start, cpu_seconds=process_time() - cpu_start)
    points: list[FieldScanPoint] = []
    for idx, (strength, basis, field_energies, inc_ch, inc_th) in enumerate(
        zip(strengths_au, channels, per_field_energies, per_field_incident, per_field_threshold, strict=True)
    ):
        res = results_by_field.get(idx)
        if res is None:
            res = _empty_scattering_result(basis, field_energies, propagation_config)
        else:
            res = replace(res, timing=total_timing)
        points.append(
            FieldScanPoint(
                strength_au=strength,
                energy_zero=float(basis.energy_zero),
                energies=field_energies,
                result=res,
                incident_channel=inc_ch,
                incident_threshold=inc_th,
            )
        )

    peak_memory_mb = peak_bytes / _MEBIBYTE
    logger.info(
        "Completed field scan: {} strengths, BF contractions={}, peak_workspace={:.2f} MiB, {}",
        len(points),
        contractions,
        peak_memory_mb,
        total_timing,
    )
    return FieldScanResult(
        strengths_au=strengths_au,
        energies=requested_energies,
        points=tuple(points),
        bf_contractions=contractions,
        potential_grid_size=grid_size,
        peak_memory_mb=peak_memory_mb,
        energy_mode=energy_mode,
        timing=total_timing,
    )
