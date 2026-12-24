"""Field-strength scans with shared field-free data, BF V^K, and SF V_c projections."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import ceil
from numbers import Integral
from pathlib import Path
from time import perf_counter, process_time
from typing import Literal, overload

import jax
import numpy as np
from loguru import logger
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import gauss_legendre_dvr
from pyticc.basis.monomer.axial import magnetic_input, prepare_axial
from pyticc.basis.monomer.electric import build_atom_electric, build_diatom_electric, prepare_dipole_operator
from pyticc.basis.monomer.magnetic import build_magnetic
from pyticc.constants import ElectricFieldUnit, MagneticFieldUnit, electric_field_to_au, magnetic_field_to_au
from pyticc.electric import ElectricResponseTable, ElectronicElectricResponseTable, load_response_csv
from pyticc.energy import EnergyInput, get_Etot
from pyticc.magnetic.operators import MagneticConstantsInput, PreparedMagneticOperator, prepare_magnetic_operator
from pyticc.match.finalize import finalize_scattering
from pyticc.matrix.centrifugal import get_Umat_FieldSF
from pyticc.matrix.interaction.projection import interaction_workspace
from pyticc.matrix.interaction.spin_kernels import contract_spin_vbasis_by_K_device, device_spin_vbasis_by_K
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.spin_resolved import SpinResolvedPES, as_spin_resolved_pes
from pyticc.propagation.config import Propagation
from pyticc.propagation.device import resolve_device
from pyticc.propagation.grid import iter_radial_windows, radial_window_size
from pyticc.propagation.runner import (
    _MEBIBYTE,
    _advance_window,
    _correction_workspace_bytes,
    _interaction_to_W_device,
    _interaction_to_W_host,
    _interaction_workspace_bytes,
    _window_points,
)
from pyticc.result import ScatteringResult, Timing
from pyticc.scattering.energy_transfer.field_bf import (
    FieldBFVBasis,
    contract_field_bf_vk,
    field_vbasis_grid_metrics,
    prepare_field_bf_vbasis,
    resolve_field_quadrature,
)
from pyticc.scattering.energy_transfer.field_terms import FieldInteractions
from pyticc.scattering.potential import CompressionMode, PotentialGrid, StoragePath, prepare_potential
from pyticc.scattering.solver import _empty_scattering_result
from pyticc.spin.electric_channel import ElectricChannelBasis
from pyticc.spin.electric_shared import (
    SharedCoupledPlan,
    assemble_dressed_from_coupled,
    assemble_dressed_from_coupled_device,
    assemble_shared_coupled_blocks,
    assemble_shared_coupled_blocks_device,
    build_shared_coupled_plan,
    device_shared_coupled_plan,
)
from pyticc.spin.field_transform import build_field_transform
from pyticc.spin.magnetic_channel import MagneticChannelBasis
from pyticc.spin.monomer import Monomer
from pyticc.system import ChannelSpec, ScattSystem, build_system
from pyticc.tensor.compiler import TensorTerm
from pyticc.tensor.field import FieldTerm

FieldChannelBasis = ElectricChannelBasis | MagneticChannelBasis
IncidentChannelSelector = int | Callable[[FieldChannelBasis], int]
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
    reduced_mass: float | None = None
    field_kind: Literal["electric", "magnetic"] = "electric"
    field_unit: str = "au"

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


def _resolve_incident_channel(selector: IncidentChannelSelector, basis: FieldChannelBasis) -> int:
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
        grid.require_axis(coordinate, nodes)
        grid.require_axis(axis, weights, weight=True)


def _propagate_field_batch(
    active_field_indices: list[int],
    channels: list[FieldChannelBasis],
    per_field_energies: list[NDArray[np.float64]],
    potential_grid: PotentialGrid,
    bf_vbasis: FieldBFVBasis,
    shared_plan: SharedCoupledPlan,
    interactions: FieldInteractions | None,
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
        memory_mb=radial_budget_mb,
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
        memory_mb=radial_budget_mb,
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
    Umat_list = [get_Umat_FieldSF(channels[idx]) for idx in active_field_indices]
    dev_E_int = tuple(jax.device_put(arr, dev) for arr in E_int_list) if device_kernels else ()
    dev_Umat = tuple(jax.device_put(arr, dev) for arr in Umat_list) if device_kernels else ()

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
                raw = potential_grid.take_device(new_points, dev)
                vk = contract_spin_vbasis_by_K_device(bf_vbasis.vbasis, vbasis_handle, raw, dev)
                new_points_dev = jax.device_put(new_points, dev)
            else:
                raw = np.asarray(potential_grid.take(new_points))
                vk = contract_field_bf_vk(bf_vbasis, raw)
            raw_bytes = _array_nbytes(raw)
            del raw
            vk_bytes = _array_nbytes(vk if device_kernels else vk.matrices)
            vc = assemble_shared_coupled_blocks_device(plan_device, vk) if device_kernels else assemble_shared_coupled_blocks(shared_plan, vk)
            del vk
            if interactions is not None:
                vc = interactions.add(vc, new_points, dev if device_kernels else None)
            vc_bytes = _array_nbytes(vc)
            contractions += 1
            peak_bytes = max(peak_bytes, total_state_bytes + vk_bytes + max(raw_bytes, vc_bytes))
            for i, original in enumerate(active_field_indices):
                if device_kernels:
                    vd = assemble_dressed_from_coupled_device(plan_device.fields[i], vc, dev)
                    new_W = _interaction_to_W_device(vd, new_points_dev, dev_E_int[i], dev_Umat[i], reduced_mass)
                else:
                    vd = assemble_dressed_from_coupled(shared_plan.fields[i], vc)
                    new_W = _interaction_to_W_host(vd, new_points, E_int_list[i], Umat_list[i], reduced_mass)
                del vd
                points = _window_points(new_W, cached_W[i] if reuse_endpoint else None, dev)
                del new_W
                cached_W[i] = np.asarray(points[-1]) if offload_states else points[-1].copy()
                peak_bytes = max(peak_bytes, total_state_bytes + vc_bytes + _array_nbytes(points))
                state = _advance_window(
                    Y_states[i],
                    points,
                    per_field_energies[original],
                    reduced_mass,
                    sector_half_steps,
                    dev,
                    propagation_config,
                    correction_workspace_bytes,
                )
                del points
                if memory_constrained and not offload_states:
                    state.block_until_ready()
                Y_states[i] = np.asarray(state) if offload_states else state
                del state
            del vc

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


def _scan_terms(x, y, kind, left, right, exchange):
    ax = prepare_axial(x, kind, left)
    ay = prepare_axial(y, kind, right)
    if (
        x is y
        and len(left) == len(right)
        and all(a.factor == b.factor and np.array_equal(a.coefficient, b.coefficient) for a, b in zip(left, right, strict=True))
    ):
        ay = ax
    if exchange and ax is not ay:
        raise ValueError("Exchange symmetry requires identical field_terms_X and field_terms_Y")
    return ax, ay


def scan_electric(
    monomer_X: Monomer,
    monomer_Y: Monomer,
    response_X: ElectricResponseTable | ElectronicElectricResponseTable | str | Path | None,
    response_Y: ElectricResponseTable | ElectronicElectricResponseTable | str | Path | None,
    strengths: Sequence[float] | NDArray[np.float64],
    energies: EnergyInput,
    *,
    M: float,
    field_terms_X: Sequence[FieldTerm] = (),
    field_terms_Y: Sequence[FieldTerm] = (),
    interaction_terms: tuple[TensorTerm, ...] = (),
    lmax: int,
    potential: PESWrapper | LambdaPES | SpinResolvedPES,
    reduced_mass: float,
    channel: ChannelSpec | None = None,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    n_theta: int | None = None,
    n_theta_X: int | None = None,
    n_theta_Y: int | None = None,
    n_phi: int | None = None,
    processes: int = 1,
    potential_grid: PotentialGrid | None = None,
    propagation: Propagation | None = None,
    molecule_exchange: int = 0,
    reflection_symmetry: int = 0,
    unit: ElectricFieldUnit = "au",
    energy_mode: ScanEnergyMode | None = None,
    incident_channel: IncidentChannelSelector | None = None,
    storage: StoragePath = None,
    memory_mb: float = 512.0,
    compression: CompressionMode = "fast",
    overwrite: bool = False,
    reuse: bool = True,
    _use_device_kernels: bool | None = None,
) -> FieldScanResult:
    r"""
    Scan electric-field strengths with window-major shared BF V^K and SF V_c contraction.

    Field-free monomers, response interpolation, fixed-m Stark
    matrices, raw two- or five-dimensional PES grids, union BF V^K projections, and
    field-independent (two_J, parity) V_c blocks are shared within each field
    batch and radial window. If the propagation budget cannot keep all fields
    active together, the radial windows are repeated for smaller field batches.
    The budget and peak-workspace estimate cover radial arrays and active states.
    Prepared bases, JAX runtime memory, and completed results are outside this
    estimate. At least one field and one radial sector are processed at a time.

    Inputs:
        monomer_X, monomer_Y: Monomer - field-free atom or diatom X and diatom Y
        interaction_terms: field-independent scalar pair interactions in the field-free monomer order
        field_terms_X, field_terms_Y: additional bound electric operators for each monomer
        response_X, response_Y: response table or CSV path for each monomer (None for atoms)
        strengths: sequence - signed field strengths in the selected unit
        energies: EnergyInput - total energies in atomic units (relative to each
            field's ground zero), or collision energies above ``incident_channel``
            when ``energy_mode='collision'`` or ``incident_channel`` is provided
        M: float - conserved total SF projection
        lmax: int - largest end-over-end angular momentum
        potential: PESWrapper | LambdaPES | SpinResolvedPES - interaction PES
        reduced_mass: float - collision reduced mass in atomic units
        channel: ChannelSpec | None - threshold selections
        boundaries: Sequence[float] - radial interval boundaries in bohr
        half_steps: Sequence[float] - radial propagation half-steps in bohr
        n_theta: int | None - atom-diatom angular order (default 24)
        n_theta_X, n_theta_Y, n_phi: int | None - requested PES quadrature orders.
            Omitted orders use the supplied grid's values or default to 15, 15,
            and 12 for a prepared or automatically reopened grid.
        processes: int - PES evaluation worker count
        potential_grid: PotentialGrid | None - optional shared raw PES grid
            (A+BC_electric, AB+CD_electric or field-free SPIN_RESOLVED)
        propagation: Propagation | None - propagation settings
        molecule_exchange: int - identical-monomer exchange eigenvalue, or zero
        reflection_symmetry: int - M=0 reflection eigenvalue (+1/-1), or zero
        unit: ElectricFieldUnit - au or kV/cm
        energy_mode: ScanEnergyMode | None - 'total' or 'collision'; inferred
            from ``incident_channel`` when omitted
        incident_channel: int | Callable[[ElectricChannelBasis], int] | None -
            optional incident channel selector; when given, ``energies`` are
            treated as collision energies above that channel's threshold at each
            field strength and converted to per-field total energies
        storage, memory_mb, compression, overwrite: forwarded to
            ``prepare_potential`` when ``potential_grid`` is None

    Returns:
        scan: FieldScanResult - one complete result per requested field strength
    """
    wall_start = perf_counter()
    cpu_start = process_time()
    if not isinstance(monomer_X, Monomer) or not isinstance(monomer_Y, Monomer):
        raise TypeError("scan_electric requires two Monomer objects")
    if not monomer_Y.is_diatom:
        raise TypeError("scan_electric requires a diatom Y")
    atom = monomer_X.is_atom
    if atom and (response_X is not None or molecule_exchange):
        raise ValueError("Atomic X requires response_X=None and molecule_exchange=0")
    if atom and any(order is not None for order in (n_theta_X, n_theta_Y, n_phi)):
        raise ValueError("Atom-diatom scans use n_theta only")
    if not atom and n_theta is not None:
        raise ValueError("Diatom-diatom scans use n_theta_X, n_theta_Y and n_phi")
    if n_theta is not None and (isinstance(n_theta, bool) or not isinstance(n_theta, (int, np.integer)) or n_theta < 1):
        raise ValueError("n_theta must be a positive integer")
    if not np.isfinite(reduced_mass) or reduced_mass <= 0.0:
        raise ValueError("scan_electric requires a positive finite collision reduced mass")
    if energy_mode is None:
        inferred_mode: ScanEnergyMode = "collision" if incident_channel is not None else "total"
    else:
        if energy_mode not in ("total", "collision"):
            raise ValueError("energy_mode must be 'total' or 'collision'")
        inferred_mode = energy_mode
    if inferred_mode == "collision" and incident_channel is None:
        raise ValueError("energy_mode='collision' requires incident_channel")
    if inferred_mode == "total" and incident_channel is not None:
        raise ValueError("incident_channel requires energy_mode='collision'")

    strengths_au = tuple(float(electric_field_to_au(value, unit)) for value in strengths)
    if not strengths_au:
        raise ValueError("At least one field strength is required")
    channel_spec = ChannelSpec() if channel is None else channel
    propagation_config = Propagation() if propagation is None else propagation
    requested_energies = get_Etot(energies)
    if inferred_mode == "collision" and np.any(requested_energies <= 0.0):
        raise ValueError("Collision energies must be strictly positive for the incident channel to be open")
    requested_orders = (None, n_theta, None) if atom else (n_theta_X, n_theta_Y, n_phi)
    if potential_grid is not None:
        _validate_scan_grid(potential_grid, boundaries, half_steps, requested_orders)

    axial_X, axial_Y = _scan_terms(monomer_X, monomer_Y, "Electric", field_terms_X, field_terms_Y, molecule_exchange)
    response_X_table = _load_response(response_X)
    response_Y_table = _load_response(response_Y)
    atom_basis = build_atom_electric(monomer_X) if atom and axial_X is None else None
    op_X = None if atom else prepare_dipole_operator(monomer_X, response_X_table)
    if molecule_exchange:
        if monomer_X is not monomer_Y:
            raise ValueError("molecule_exchange requires the same field-free monomer object for X and Y")
        if response_X_table is not response_Y_table:
            op_Y_check = prepare_dipole_operator(monomer_Y, response_Y_table)
            if any(
                not np.allclose(op_X.radial.get(key, 0.0), op_Y_check.radial.get(key, 0.0), rtol=1e-12, atol=1e-15)
                for key in op_X.radial.keys() | op_Y_check.radial.keys()
            ):
                raise ValueError("molecule_exchange requires identical electric response tables for monomer_X and monomer_Y")
        op_Y = op_X
    elif monomer_X is monomer_Y and response_X_table is response_Y_table:
        op_Y = op_X
    else:
        op_Y = prepare_dipole_operator(monomer_Y, response_Y_table)

    resolved = as_spin_resolved_pes(potential, monomer_X, monomer_Y) if isinstance(potential, LambdaPES) else potential

    systems: list[ScattSystem] = []
    channels: list[ElectricChannelBasis] = []
    per_field_energies: list[NDArray[np.float64]] = []
    per_field_incident: list[int | None] = []
    per_field_threshold: list[float | None] = []
    for strength in strengths_au:
        if atom:
            dressed_X = atom_basis if atom_basis is not None else build_atom_electric(monomer_X, electric_strength=strength, axial=axial_X)
        else:
            dressed_X = build_diatom_electric(monomer_X, electric_strength=strength, dipole_operator=op_X, axial=axial_X)
        dressed_Y = (
            dressed_X
            if op_X is op_Y and axial_X is axial_Y
            else build_diatom_electric(monomer_Y, electric_strength=strength, dipole_operator=op_Y, axial=axial_Y)
        )

        system = build_system(
            dressed_X,
            dressed_Y,
            M=M,
            lmax=lmax,
            channel=channel_spec,
            interaction_terms=interaction_terms,
            potential=resolved,
            reduced_mass=reduced_mass,
            molecule_exchange=molecule_exchange,
            reflection_symmetry=reflection_symmetry,
        )
        if not isinstance(system.basis, ElectricChannelBasis):
            raise TypeError("scan_electric expected ElectricChannelBasis from build_system")
        basis = system.basis
        if basis.n_channel == 0 and not (basis.molecule_exchange or basis.reflection_symmetry):
            raise ValueError(f"scan_electric requires at least one retained channel at field {strength:g} a.u.")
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

    theta_X = 15 if n_theta_X is None else n_theta_X
    theta_Y = 15 if n_theta_Y is None else n_theta_Y
    phi = 12 if n_phi is None else n_phi
    theta = 24 if n_theta is None else n_theta
    return _run_field_scan(
        wall_start=wall_start,
        cpu_start=cpu_start,
        monomer_X=monomer_X,
        monomer_Y=monomer_Y,
        resolved=resolved,
        systems=systems,
        channels=list(channels),
        per_field_energies=per_field_energies,
        per_field_incident=per_field_incident,
        per_field_threshold=per_field_threshold,
        strengths_au=strengths_au,
        requested_energies=requested_energies,
        energy_mode=inferred_mode,
        potential_grid=potential_grid,
        boundaries=boundaries,
        half_steps=half_steps,
        grid_orders=dict(n_theta=theta) if atom else dict(n_theta_X=theta_X, n_theta_Y=theta_Y, n_phi=phi),
        requested_orders=requested_orders,
        processes=processes,
        storage=storage,
        memory_mb=memory_mb,
        compression=compression,
        overwrite=overwrite,
        reuse=reuse,
        propagation_config=propagation_config,
        molecule_exchange=molecule_exchange,
        reduced_mass=float(reduced_mass),
        field_kind="electric",
        field_unit=unit,
        use_device_kernels=_use_device_kernels,
    )


def _run_field_scan(
    *,
    wall_start: float,
    cpu_start: float,
    monomer_X: Monomer,
    monomer_Y: Monomer,
    resolved: PESWrapper | SpinResolvedPES,
    systems: list[ScattSystem],
    channels: list[FieldChannelBasis],
    per_field_energies: list[NDArray[np.float64]],
    per_field_incident: list[int | None],
    per_field_threshold: list[float | None],
    strengths_au: tuple[float, ...],
    requested_energies: NDArray[np.float64],
    energy_mode: ScanEnergyMode,
    potential_grid: PotentialGrid | None,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    grid_orders: dict[str, int],
    requested_orders: tuple[int | None, int | None, int | None],
    processes: int,
    storage: StoragePath,
    memory_mb: float,
    compression: CompressionMode,
    overwrite: bool,
    reuse: bool,
    propagation_config: Propagation,
    molecule_exchange: int,
    reduced_mass: float,
    field_kind: Literal["electric", "magnetic"],
    field_unit: str,
    use_device_kernels: bool | None,
) -> FieldScanResult:
    active_field_indices = [idx for idx, basis in enumerate(channels) if basis.n_channel > 0]
    if not active_field_indices:
        empty_points = tuple(
            FieldScanPoint(
                strength_au=strength,
                energy_zero=float(basis.energy_zero),
                energies=field_energies,
                result=_empty_scattering_result(basis, field_energies, propagation_config, reduced_mass=reduced_mass),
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
            reduced_mass=float(reduced_mass),
            field_kind=field_kind,
            field_unit=field_unit,
        )

    if potential_grid is None:
        potential_grid = prepare_potential(
            systems[active_field_indices[0]],
            boundaries,
            half_steps,
            **grid_orders,
            processes=processes,
            storage=storage,
            memory_mb=memory_mb,
            compression=compression,
            overwrite=overwrite,
            reuse=reuse,
        )
        resolved_orders = (
            (None, grid_orders["n_theta"], None)
            if "n_theta" in grid_orders
            else (grid_orders["n_theta_X"], grid_orders["n_theta_Y"], grid_orders["n_phi"])
        )
        _validate_scan_grid(potential_grid, boundaries, half_steps, resolved_orders)
    else:
        _validate_scan_grid(potential_grid, boundaries, half_steps, requested_orders)

    quad = resolve_field_quadrature(
        potential_grid,
        monomer_X,
        monomer_Y,
        resolved,
        molecule_exchange=molecule_exchange,
        expected_type=systems[active_field_indices[0]].scattering_type,
    )

    active_transforms = [
        build_field_transform(channels[idx].monomer_X.monomer, channels[idx].monomer_Y.monomer, channels[idx]) for idx in active_field_indices
    ]
    bf_vbasis = prepare_field_bf_vbasis(active_transforms, resolved, quadrature=quad)
    shared_plan = build_shared_coupled_plan(active_transforms, bf_vbasis.a_labels)
    terms = systems[active_field_indices[0]].interaction_terms
    interactions = FieldInteractions(shared_plan, quad, terms) if terms else None
    grid_size, interaction_itemsize = field_vbasis_grid_metrics(bf_vbasis)

    selected_device = resolve_device(propagation_config.device)
    dev: JaxDevice = selected_device.device
    device_kernels = (dev.platform == "gpu") if use_device_kernels is None else bool(use_device_kernels)
    state_itemsize = max(np.dtype(np.complex128 if propagation_config.boundary == "capture" else np.float64).itemsize, interaction_itemsize)
    state_bytes = [(per_field_energies[idx].size + 1) * channels[idx].n_channel ** 2 * state_itemsize for idx in active_field_indices]
    vk_elements = sum(indices.size**2 for indices in bf_vbasis.a_indices_by_K.values())
    max_field_elements = max(channels[idx].n_channel ** 2 for idx in active_field_indices)
    vc_elements = shared_plan.vc_elements_per_point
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
            interactions,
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
            res = _empty_scattering_result(basis, field_energies, propagation_config, reduced_mass=reduced_mass)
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
        "Completed {} field scan: {} strengths, BF contractions={}, peak_workspace={:.2f} MiB, {}",
        field_kind,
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
        reduced_mass=float(reduced_mass),
        field_kind=field_kind,
        field_unit=field_unit,
    )


def _same_magnetic_operator(left: PreparedMagneticOperator, right: PreparedMagneticOperator) -> bool:
    if left.monomer is not right.monomer or set(left.blocks) != set(right.blocks):
        return False
    for key, block in left.blocks.items():
        other = right.blocks[key]
        if block.levels != other.levels or not np.array_equal(block.matrix, other.matrix):
            return False
    return True


def _resolve_magnetic_incident_channel(selector: IncidentChannelSelector | Mapping[str, float], basis: MagneticChannelBasis) -> int:
    if not isinstance(selector, Mapping):
        return _resolve_incident_channel(selector, basis)
    from pyticc.quantum import doubled

    keys = ("m_X", "parity_X", "alpha_X", "m_Y", "parity_Y", "alpha_Y", "l")
    if set(selector) != set(keys):
        raise ValueError(f"incident_channel must contain exactly {', '.join(keys)}")
    for name, value in selector.items():
        if name in ("m_X", "m_Y"):
            doubled(value, name, signed=True)
        elif isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"incident_channel.{name} must be an integer")
    for index, channel in enumerate(basis):
        if all(getattr(channel, key) == selector[key] for key in keys):
            return index
    raise ValueError(f"No incident_channel matching {dict(selector)} at B={basis.magnetic_strength:g} a.u.")


def scan_magnetic(
    monomer_X: Monomer,
    monomer_Y: Monomer,
    zeeman_X: MagneticConstantsInput | PreparedMagneticOperator | None,
    zeeman_Y: MagneticConstantsInput | PreparedMagneticOperator | None,
    strengths: Sequence[float] | NDArray[np.float64],
    energies: EnergyInput,
    *,
    M: float,
    field_terms_X: Sequence[FieldTerm] = (),
    field_terms_Y: Sequence[FieldTerm] = (),
    interaction_terms: tuple[TensorTerm, ...] = (),
    system_parity: int,
    lmax: int,
    potential: PESWrapper | LambdaPES | SpinResolvedPES,
    reduced_mass: float,
    channel: ChannelSpec | None = None,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    n_theta: int | None = None,
    n_theta_X: int | None = None,
    n_theta_Y: int | None = None,
    n_phi: int | None = None,
    processes: int = 1,
    potential_grid: PotentialGrid | None = None,
    propagation: Propagation | None = None,
    molecule_exchange: int = 0,
    unit: MagneticFieldUnit = "au",
    energy_mode: ScanEnergyMode | None = None,
    incident_channel: IncidentChannelSelector | Mapping[str, float] | None = None,
    storage: StoragePath = None,
    memory_mb: float = 512.0,
    compression: CompressionMode = "fast",
    overwrite: bool = False,
    reuse: bool = True,
    _use_device_kernels: bool | None = None,
) -> FieldScanResult:
    r"""Scan magnetic-field strengths with shared BF V^K and SF V_c contraction.

    Uses PreparedMagneticOperator caching across every field strength, rebuilds
    only the Magnetic and MagneticChannelBasis per field,
    and reuses the radial-window streaming propagation engine of scan_electric.

    In collision mode, an integer selects an energy-sorted index at each field.
    To keep fixed channel labels, supply a mapping with m_X, parity_X,
    alpha_X, m_Y, parity_Y, alpha_Y and l. Within each (m, parity) block,
    alpha follows energy order. Use a callable for other tracking conventions.

    Formula:
        V_d(R,B) = U(B)^† [T^† V_BF(R) T] U(B).
        T maps coupled states to normalized BF channels. U maps dressed
        channels to coupled states. The bracket is shared across fields.
        In collision mode E_tot(B) = E_int[incident_channel(B)] + E_coll.

    Inputs:
        monomer_X, monomer_Y: field-free atom or diatom X and diatom Y
        interaction_terms: field-independent scalar pair interactions in the field-free monomer order
        field_terms_X, field_terms_Y: additional bound magnetic operators for each monomer
        zeeman_X, zeeman_Y: monomer constants or prepared magnetic operators
        strengths, unit: signed axial fields in au, T, G, mT or kG
        energies, energy_mode: one-dimensional total or collision energies in Hartree
        incident_channel: zero-based index, channel labels or basis-to-index callable
        M, system_parity, lmax: projection, parity (+1 or -1), maximum L
        potential, reduced_mass: field-independent PES and mass in electron masses
        channel, molecule_exchange: threshold cuts and exchange eigenvalue (0 disables)
        boundaries, half_steps: radial sector boundaries and half steps in bohr
        n_theta, n_theta_X, n_theta_Y, n_phi: angular quadrature orders for 1+2 or 2+2
        processes, potential_grid, propagation: PES workers, optional raw grid and solver settings
        storage, memory_mb, compression, overwrite, reuse: raw grid persistence settings

    Returns:
        FieldScanResult in input field order, with thresholds and total energies in Hartree.
    """
    wall_start = perf_counter()
    cpu_start = process_time()
    if not isinstance(monomer_X, Monomer) or not isinstance(monomer_Y, Monomer):
        raise TypeError("scan_magnetic requires two Monomer objects")
    if not monomer_Y.is_diatom:
        raise TypeError("scan_magnetic requires a diatom Y")
    atom = monomer_X.is_atom
    if atom and molecule_exchange:
        raise ValueError("Atomic X requires molecule_exchange=0")
    if atom and any(order is not None for order in (n_theta_X, n_theta_Y, n_phi)):
        raise ValueError("Atom-diatom scans use n_theta only")
    if not atom and n_theta is not None:
        raise ValueError("Diatom-diatom scans use n_theta_X, n_theta_Y and n_phi")
    if n_theta is not None and (isinstance(n_theta, bool) or not isinstance(n_theta, (int, np.integer)) or n_theta < 1):
        raise ValueError("n_theta must be a positive integer")
    if not np.isfinite(reduced_mass) or reduced_mass <= 0.0:
        raise ValueError("scan_magnetic requires a positive finite collision reduced mass")
    if energy_mode is None:
        inferred: ScanEnergyMode = "collision" if incident_channel is not None else "total"
    else:
        if energy_mode not in ("total", "collision"):
            raise ValueError("energy_mode must be 'total' or 'collision'")
        inferred = energy_mode
    if inferred == "collision" and incident_channel is None:
        raise ValueError("energy_mode='collision' requires incident_channel")
    if inferred == "total" and incident_channel is not None:
        raise ValueError("incident_channel requires energy_mode='collision'")

    strengths_au = tuple(float(magnetic_field_to_au(value, unit)) for value in strengths)
    if not strengths_au:
        raise ValueError("At least one magnetic-field strength is required")
    channel_spec = ChannelSpec() if channel is None else channel
    propagation_config = Propagation() if propagation is None else propagation
    requested_energies = get_Etot(energies)
    if inferred == "collision" and np.any(requested_energies <= 0.0):
        raise ValueError("Collision energies must be strictly positive for the incident channel to be open")

    axial_X, axial_Y = _scan_terms(monomer_X, monomer_Y, "Magnetic", field_terms_X, field_terms_Y, molecule_exchange)
    zeeman_X = magnetic_input(monomer_X, zeeman_X, field_terms_X)
    zeeman_Y = magnetic_input(monomer_Y, zeeman_Y, field_terms_Y)
    op_X = zeeman_X if isinstance(zeeman_X, PreparedMagneticOperator) else prepare_magnetic_operator(monomer_X, zeeman_X)
    if op_X.monomer is not monomer_X:
        raise ValueError("zeeman_X PreparedMagneticOperator must belong to monomer_X")
    if molecule_exchange:
        if monomer_X is not monomer_Y:
            raise ValueError("molecule_exchange requires the same field-free monomer object for X and Y")
        if zeeman_X is zeeman_Y or (not isinstance(zeeman_X, PreparedMagneticOperator) and zeeman_X == zeeman_Y):
            op_Y = op_X
        else:
            op_Y = zeeman_Y if isinstance(zeeman_Y, PreparedMagneticOperator) else prepare_magnetic_operator(monomer_Y, zeeman_Y)
            if op_Y.monomer is not monomer_Y:
                raise ValueError("zeeman_Y PreparedMagneticOperator must belong to monomer_Y")
            if not _same_magnetic_operator(op_X, op_Y):
                raise ValueError("molecule_exchange requires identical Zeeman operators for monomer_X and monomer_Y")
            op_Y = op_X
    elif monomer_X is monomer_Y and (zeeman_X is zeeman_Y or (not isinstance(zeeman_X, PreparedMagneticOperator) and zeeman_X == zeeman_Y)):
        op_Y = op_X
    else:
        op_Y = zeeman_Y if isinstance(zeeman_Y, PreparedMagneticOperator) else prepare_magnetic_operator(monomer_Y, zeeman_Y)
        if op_Y.monomer is not monomer_Y:
            raise ValueError("zeeman_Y PreparedMagneticOperator must belong to monomer_Y")

    requested_orders = (None, n_theta, None) if atom else (n_theta_X, n_theta_Y, n_phi)
    if potential_grid is not None:
        _validate_scan_grid(potential_grid, boundaries, half_steps, requested_orders)

    resolved = as_spin_resolved_pes(potential, monomer_X, monomer_Y) if isinstance(potential, LambdaPES) else potential
    systems: list[ScattSystem] = []
    channels: list[FieldChannelBasis] = []
    per_field_energies: list[NDArray[np.float64]] = []
    per_field_incident: list[int | None] = []
    per_field_threshold: list[float | None] = []
    share_dressed = monomer_X is monomer_Y and op_X is op_Y and axial_X is axial_Y
    for strength in strengths_au:
        dressed_X = build_magnetic(monomer_X, op_X, magnetic_strength=strength, axial=axial_X)
        dressed_Y = dressed_X if share_dressed else build_magnetic(monomer_Y, op_Y, magnetic_strength=strength, axial=axial_Y)
        system = build_system(
            dressed_X,
            dressed_Y,
            M=M,
            system_parity=system_parity,
            lmax=lmax,
            channel=channel_spec,
            interaction_terms=interaction_terms,
            potential=resolved,
            reduced_mass=reduced_mass,
            molecule_exchange=molecule_exchange,
        )
        if not isinstance(system.basis, MagneticChannelBasis):
            raise TypeError("scan_magnetic expected MagneticChannelBasis from build_system")
        basis = system.basis
        if basis.n_channel == 0 and not basis.molecule_exchange:
            raise ValueError(f"scan_magnetic requires at least one retained channel at field {strength:g} a.u.")
        systems.append(system)
        channels.append(basis)
        if inferred == "total":
            per_field_energies.append(requested_energies)
            per_field_incident.append(None)
            per_field_threshold.append(None)
        elif basis.n_channel == 0:
            raise ValueError(f"No incident channel is available in the empty symmetry block at field {strength:g} a.u.")
        else:
            assert incident_channel is not None
            ch_idx = _resolve_magnetic_incident_channel(incident_channel, basis)
            if isinstance(incident_channel, Integral) and len(channels) > 1:
                first, current = channels[0][ch_idx], basis[ch_idx]
                if replace(first, E_int=current.E_int) != current:
                    logger.warning(
                        "incident_channel={} changed quantum numbers at B={} a.u. Use a quantum-number mapping to track a channel.", ch_idx, strength
                    )
            threshold = float(basis.E_int[ch_idx])
            total_energies = get_Etot(threshold + requested_energies)
            if np.any(total_energies <= threshold):
                raise ValueError(f"Collision energy is too small to open the incident channel at field {strength:g} a.u.")
            per_field_energies.append(total_energies)
            per_field_incident.append(ch_idx)
            per_field_threshold.append(threshold)

    theta_X = 15 if n_theta_X is None else n_theta_X
    theta_Y = 15 if n_theta_Y is None else n_theta_Y
    phi = 12 if n_phi is None else n_phi
    theta = 24 if n_theta is None else n_theta
    return _run_field_scan(
        wall_start=wall_start,
        cpu_start=cpu_start,
        monomer_X=monomer_X,
        monomer_Y=monomer_Y,
        resolved=resolved,
        systems=systems,
        channels=channels,
        per_field_energies=per_field_energies,
        per_field_incident=per_field_incident,
        per_field_threshold=per_field_threshold,
        strengths_au=strengths_au,
        requested_energies=requested_energies,
        energy_mode=inferred,
        potential_grid=potential_grid,
        boundaries=boundaries,
        half_steps=half_steps,
        grid_orders=dict(n_theta=theta) if atom else dict(n_theta_X=theta_X, n_theta_Y=theta_Y, n_phi=phi),
        requested_orders=requested_orders,
        processes=processes,
        storage=storage,
        memory_mb=memory_mb,
        compression=compression,
        overwrite=overwrite,
        reuse=reuse,
        propagation_config=propagation_config,
        molecule_exchange=molecule_exchange,
        reduced_mass=float(reduced_mass),
        field_kind="magnetic",
        field_unit=unit,
        use_device_kernels=_use_device_kernels,
    )
