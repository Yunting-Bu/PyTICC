"""Unified fixed-arrangement scattering driver for X + Y (atom or diatom, FS or HFS)."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import cast

import jax
import numpy as np
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import gauss_legendre_dvr
from pyticc.matrix.interaction import dd_ele_nuc as dd_en
from pyticc.matrix.interaction import spin_kernels as vmat
from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature
from pyticc.pes.adiabatic import PESWrapper, get_Vgrid_atom_diatom, get_Vgrid_diatom_diatom
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.molecule_exchange import validate_exchange_potential, validate_exchange_quadrature, validate_exchange_spin_potential
from pyticc.pes.spin_resolved import SpinResolvedPES, as_spin_resolved_pes, get_spin_resolved_grid
from pyticc.scattering.hamiltonian import HamiltonianArray, ScattHamiltonian
from pyticc.scattering.potential import (
    ArchivedArray,
    CompressionMode,
    PotentialGrid,
    StoragePath,
    _potential_radial_grid,
    _require_type,
    build_potential_grid,
)
from pyticc.spin.channel import SpinChannelBasis
from pyticc.spin.monomer import SpinMonomerBasis
from pyticc.system import ScatteringType, ScattSystem

_SCATTERING_TYPE = ScatteringType.SPIN_RESOLVED


def _require_system(system: ScattSystem) -> SpinChannelBasis:
    if not isinstance(system.monomer_X, SpinMonomerBasis) or not isinstance(system.monomer_Y, SpinMonomerBasis):
        raise TypeError("Spin-resolved scattering requires two SpinMonomerBasis monomers")
    if not isinstance(system.potential, PESWrapper | LambdaPES | SpinResolvedPES):
        raise TypeError("Spin-resolved scattering requires a PESWrapper, LambdaPES, or SpinResolvedPES")
    if not isinstance(system.basis, SpinChannelBasis):
        raise TypeError("Spin-resolved channels must be prepared by build_ScattSystem")
    basis = system.basis
    if basis.monomer_X is not system.monomer_X or basis.monomer_Y is not system.monomer_Y:
        raise ValueError("System and SpinChannelBasis must use the same monomer objects")
    if basis.molecule_exchange != system.molecule_exchange or basis.two_J != system.two_J or basis.system_parity != system.system_parity:
        raise ValueError("System and SpinChannelBasis must have the same J, P, and molecule_exchange")
    return basis


def _resolve_potential(system: ScattSystem) -> PESWrapper | SpinResolvedPES:
    """Keep scalar PESWrapper as scalar (fast path); promote LambdaPES to SpinResolvedPES."""
    if isinstance(system.potential, LambdaPES):
        assert isinstance(system.monomer_X, SpinMonomerBasis) and isinstance(system.monomer_Y, SpinMonomerBasis)
        return as_spin_resolved_pes(system.potential, system.monomer_X, system.monomer_Y)
    return cast(PESWrapper | SpinResolvedPES, system.potential)


def _spin_coordinates(pes: SpinResolvedPES) -> tuple[tuple[str, NDArray[np.float64]], ...]:
    return (
        ("two_total_spins", np.asarray(pes.two_total_spins, dtype=np.float64)),
        ("orbital_two_a_X", np.asarray([s.two_a_X for s in pes.orbital_states], dtype=np.float64)),
        ("orbital_two_a_Y", np.asarray([s.two_a_Y for s in pes.orbital_states], dtype=np.float64)),
    )


def _build_quadrature(
    mon_X: SpinMonomerBasis,
    mon_Y: SpinMonomerBasis,
    *,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
) -> tuple[AngularQuadrature, dict[str, NDArray[np.float64]]]:
    if mon_X.is_atom and mon_Y.is_atom:
        return AngularQuadrature(), {}
    if mon_X.is_atom and mon_Y.is_diatom:
        cos_t, w_t = gauss_legendre_dvr(-1.0, 1.0, n_theta)
        return AngularQuadrature(theta_Y=np.arccos(cos_t), theta_weights_Y=w_t), {"cos_theta_Y": cos_t, "w_theta_Y": w_t}
    if mon_X.is_diatom and mon_Y.is_atom:
        cos_t, w_t = gauss_legendre_dvr(-1.0, 1.0, n_theta)
        return AngularQuadrature(theta_X=np.arccos(cos_t), theta_weights_X=w_t), {"cos_theta_X": cos_t, "w_theta_X": w_t}
    cos_x, w_x = gauss_legendre_dvr(-1.0, 1.0, n_theta_X)
    cos_y, w_y = gauss_legendre_dvr(-1.0, 1.0, n_theta_Y)
    phi, w_p = gauss_legendre_dvr(0.0, np.pi, n_phi)
    return (
        AngularQuadrature(theta_X=np.arccos(cos_x), theta_weights_X=w_x, theta_Y=np.arccos(cos_y), theta_weights_Y=w_y, phi=phi, phi_weights=w_p),
        {"cos_theta_X": cos_x, "w_theta_X": w_x, "cos_theta_Y": cos_y, "w_theta_Y": w_y, "phi": phi, "w_phi": w_p},
    )


def _evaluate_raw(
    mon_X: SpinMonomerBasis,
    mon_Y: SpinMonomerBasis,
    potential: PESWrapper | SpinResolvedPES,
    radial: float | Sequence[float] | NDArray[np.float64],
    quad: AngularQuadrature,
    *,
    molecule_exchange: int = 0,
    processes: int = 1,
) -> HamiltonianArray:
    if mon_X.is_atom and mon_Y.is_atom:
        if not isinstance(potential, SpinResolvedPES):
            raise TypeError("Atom-atom scattering requires a SpinResolvedPES")
        return cast(HamiltonianArray, get_spin_resolved_grid(potential, radial, processes=processes))

    if mon_X.is_atom and mon_Y.is_diatom:
        assert quad.theta_Y is not None
        if isinstance(potential, PESWrapper):
            return cast(HamiltonianArray, get_Vgrid_atom_diatom(potential, radial, mon_Y.vib.grids, quad.theta_Y, processes=processes))
        return cast(HamiltonianArray, get_spin_resolved_grid(potential, radial, mon_Y.vib.grids, quad.theta_Y, processes=processes))

    if mon_X.is_diatom and mon_Y.is_atom:
        assert quad.theta_X is not None
        if isinstance(potential, PESWrapper):
            return cast(HamiltonianArray, get_Vgrid_atom_diatom(potential, radial, mon_X.vib.grids, quad.theta_X, processes=processes))
        return cast(HamiltonianArray, get_spin_resolved_grid(potential, radial, mon_X.vib.grids, quad.theta_X, processes=processes))

    assert quad.theta_X is not None and quad.theta_Y is not None and quad.phi is not None
    if isinstance(potential, PESWrapper):
        values = get_Vgrid_diatom_diatom(
            potential, radial, mon_X.vib.grids, mon_Y.vib.grids, quad.theta_X, quad.theta_Y, quad.phi, processes=processes
        )
        if molecule_exchange:
            validate_exchange_potential(values)
        return cast(HamiltonianArray, values)
    values = get_spin_resolved_grid(potential, radial, mon_X.vib.grids, mon_Y.vib.grids, quad.theta_X, quad.theta_Y, quad.phi, processes=processes)
    if molecule_exchange:
        validate_exchange_spin_potential(values, potential.orbital_states)
    return values


def _grid_metadata(
    mon_X: SpinMonomerBasis,
    mon_Y: SpinMonomerBasis,
    potential: PESWrapper | SpinResolvedPES,
    raw_q: dict[str, NDArray[np.float64]],
) -> tuple[tuple[tuple[str, NDArray[np.float64]], ...], tuple[tuple[str, NDArray[np.float64]], ...]]:
    coords: list[tuple[str, NDArray[np.float64]]] = []
    weights: list[tuple[str, NDArray[np.float64]]] = []
    if mon_X.is_diatom:
        coords.append(("r_X", mon_X.vib.grids))
    if mon_Y.is_diatom:
        coords.append(("r_Y", mon_Y.vib.grids))
    if mon_X.is_diatom:
        coords.append(("cos_theta_X", raw_q["cos_theta_X"]))
        weights.append(("theta_X", raw_q["w_theta_X"]))
    if mon_Y.is_diatom:
        coords.append(("cos_theta_Y", raw_q["cos_theta_Y"]))
        weights.append(("theta_Y", raw_q["w_theta_Y"]))
    if mon_X.is_diatom and mon_Y.is_diatom:
        coords.append(("phi", raw_q["phi"]))
        weights.append(("phi", raw_q["w_phi"]))
    if isinstance(potential, SpinResolvedPES):
        coords.extend(_spin_coordinates(potential))
    return tuple(coords), tuple(weights)


def _named_arrays(entries: Sequence[tuple[str, NDArray[np.float64]]], kind: str) -> dict[str, NDArray[np.float64]]:
    result: dict[str, NDArray[np.float64]] = {}
    for name, values in entries:
        key = str(name)
        if key in result:
            raise ValueError(f"Potential grid contains duplicate {kind} name {key!r}")
        result[key] = np.asarray(values, dtype=np.float64)
    return result


def validate_radial_grid_metadata(potential_grid: PotentialGrid) -> None:
    """Validate that stored radial points and sectors match boundaries and half-steps."""
    boundaries = tuple(float(value) for value in potential_grid.boundaries)
    half_steps = tuple(float(value) for value in potential_grid.half_steps)
    if not boundaries or len(half_steps) != len(boundaries) - 1:
        raise ValueError("Potential grid boundaries and half_steps have inconsistent lengths")
    if not all(np.isfinite(value) for value in boundaries + half_steps):
        raise ValueError("Potential grid boundaries and half_steps must be finite")
    if any(value <= 0.0 for value in half_steps):
        raise ValueError("Potential grid half_steps must be positive")
    _, _, expected_sectors, expected_radial = _potential_radial_grid(boundaries, half_steps)
    actual_radial = np.asarray(potential_grid.radial_points, dtype=np.float64)
    if actual_radial.shape != expected_radial.shape or not np.allclose(actual_radial, expected_radial, rtol=0.0, atol=1e-14):
        raise ValueError("Potential grid radial points do not match its boundaries and half_steps")
    if len(potential_grid.sectors) != len(expected_sectors) or any(
        sector.radial_start != expected.radial_start or sector.radial_end != expected.radial_end
        for sector, expected in zip(potential_grid.sectors, expected_sectors, strict=True)
    ):
        raise ValueError("Potential grid radial sectors do not match its boundaries and half_steps")


def _validate_cos_theta(cos_theta: NDArray[np.float64], weights: NDArray[np.float64], name: str) -> None:
    if cos_theta.ndim != 1 or cos_theta.size == 0 or weights.shape != cos_theta.shape:
        raise ValueError(f"Potential grid {name} nodes and weights must be nonempty 1D arrays of equal length")
    if not np.all(np.isfinite(cos_theta)) or not np.all(np.isfinite(weights)):
        raise ValueError(f"Potential grid {name} nodes and weights must be finite")
    if np.any(cos_theta < -1.0) or np.any(cos_theta > 1.0):
        raise ValueError(f"Potential grid cos_{name} nodes must lie on [-1, 1]")
    if cos_theta.size > 1:
        diffs = np.diff(cos_theta)
        if not (np.all(diffs > 0.0) or np.all(diffs < 0.0)):
            raise ValueError(f"Potential grid cos_{name} nodes must be unique and strictly monotonic")
    if np.any(weights <= 0.0):
        raise ValueError(f"Potential grid {name} weights must be strictly positive")
    if not np.isclose(float(np.sum(weights)), 2.0, rtol=1e-10, atol=1e-12):
        raise ValueError(f"Potential grid {name} weights must integrate cos(theta) on [-1, 1] to 2")


def _quadrature_from_potential_grid(
    potential_grid: PotentialGrid,
    mon_X: SpinMonomerBasis,
    mon_Y: SpinMonomerBasis,
    potential: PESWrapper | SpinResolvedPES,
    *,
    molecule_exchange: int = 0,
) -> tuple[AngularQuadrature, dict[str, NDArray[np.float64]]]:
    validate_radial_grid_metadata(potential_grid)
    spin_resolved = isinstance(potential, SpinResolvedPES)

    expected_coords: list[str] = []
    expected_weights: list[str] = []
    if mon_X.is_diatom:
        expected_coords.extend(("r_X", "cos_theta_X"))
        expected_weights.append("theta_X")
    if mon_Y.is_diatom:
        expected_coords.extend(("r_Y", "cos_theta_Y"))
        expected_weights.append("theta_Y")
    if mon_X.is_diatom and mon_Y.is_diatom:
        expected_coords.append("phi")
        expected_weights.append("phi")
    if spin_resolved:
        expected_coords.extend(name for name, _ in _spin_coordinates(potential))

    coords = _named_arrays(potential_grid.coordinates, "coordinate")
    weights = _named_arrays(potential_grid.weights, "weight")
    missing_c = [name for name in expected_coords if name not in coords]
    extra_c = [name for name in coords if name not in expected_coords]
    missing_w = [name for name in expected_weights if name not in weights]
    extra_w = [name for name in weights if name not in expected_weights]
    if missing_c or extra_c:
        raise ValueError(f"Potential grid coordinates do not match geometry: missing={missing_c}, extra={extra_c}")
    if missing_w or extra_w:
        raise ValueError(f"Potential grid weights do not match geometry: missing={missing_w}, extra={extra_w}")

    raw_q: dict[str, NDArray[np.float64]] = {}
    internal_shape: list[int] = []
    if mon_X.is_diatom:
        actual_rX = coords["r_X"]
        if actual_rX.shape != mon_X.vib.grids.shape or not np.allclose(actual_rX, mon_X.vib.grids, rtol=0.0, atol=1e-14):
            raise ValueError("Cached r_X PODVR grid does not match monomer_X vibrational grid")
        _validate_cos_theta(coords["cos_theta_X"], weights["theta_X"], "theta_X")
        raw_q["cos_theta_X"] = coords["cos_theta_X"]
        raw_q["w_theta_X"] = weights["theta_X"]
        internal_shape.append(actual_rX.size)
    if mon_Y.is_diatom:
        actual_rY = coords["r_Y"]
        if actual_rY.shape != mon_Y.vib.grids.shape or not np.allclose(actual_rY, mon_Y.vib.grids, rtol=0.0, atol=1e-14):
            raise ValueError("Cached r_Y PODVR grid does not match monomer_Y vibrational grid")
        _validate_cos_theta(coords["cos_theta_Y"], weights["theta_Y"], "theta_Y")
        raw_q["cos_theta_Y"] = coords["cos_theta_Y"]
        raw_q["w_theta_Y"] = weights["theta_Y"]
        internal_shape.append(actual_rY.size)
    if mon_X.is_diatom:
        internal_shape.append(raw_q["cos_theta_X"].size)
    if mon_Y.is_diatom:
        internal_shape.append(raw_q["cos_theta_Y"].size)
    if mon_X.is_diatom and mon_Y.is_diatom:
        phi = coords["phi"]
        w_phi = weights["phi"]
        if phi.ndim != 1 or phi.size == 0 or w_phi.shape != phi.shape:
            raise ValueError("Potential grid phi nodes and weights must be nonempty 1D arrays of equal length")
        if not np.all(np.isfinite(phi)) or not np.all(np.isfinite(w_phi)) or np.any(w_phi <= 0.0):
            raise ValueError("Potential grid phi quadrature must be finite with strictly positive weights")
        if np.any(phi < 0.0) or np.any(phi > 2.0 * np.pi):
            raise ValueError("Potential grid phi nodes must lie on [0, 2pi]")
        raw_q["phi"] = phi
        raw_q["w_phi"] = w_phi
        internal_shape.append(phi.size)
    if spin_resolved:
        for name, expected in _spin_coordinates(potential):
            actual = coords[name]
            if actual.shape != expected.shape or not np.array_equal(actual, expected):
                raise ValueError(f"Cached electronic-axis order for {name} does not match the PES")
        internal_shape.extend((len(potential.two_total_spins), len(potential.orbital_states), len(potential.orbital_states)))

    values = potential_grid.values
    if not isinstance(values, np.ndarray | ArchivedArray):
        raise TypeError("PotentialGrid requires in-memory or archive-backed scalar/spin-resolved values")
    if values.ndim < 1 or values.shape[0] != potential_grid.radial_points.size:
        raise ValueError("Potential grid values leading radial axis does not match radial_points")
    expected_internal = tuple(internal_shape)
    if tuple(values.shape[1:]) != expected_internal:
        raise ValueError(f"Potential grid values shape {values.shape} does not match expected internal shape {expected_internal}")

    if molecule_exchange and mon_X.is_diatom and mon_Y.is_diatom:
        chunks = (
            (values[start : start + values.radial_chunk] for start in range(0, values.shape[0], values.radial_chunk))
            if isinstance(values, ArchivedArray)
            else (values,)
        )
        for chunk in chunks:
            if spin_resolved:
                validate_exchange_spin_potential(chunk, potential.orbital_states)
            else:
                validate_exchange_potential(chunk)
    quad = AngularQuadrature(
        theta_X=None if "cos_theta_X" not in raw_q else np.arccos(raw_q["cos_theta_X"]),
        theta_weights_X=raw_q.get("w_theta_X"),
        theta_Y=None if "cos_theta_Y" not in raw_q else np.arccos(raw_q["cos_theta_Y"]),
        theta_weights_Y=raw_q.get("w_theta_Y"),
        phi=raw_q.get("phi"),
        phi_weights=raw_q.get("w_phi"),
    )
    quad.validate_for(mon_X, mon_Y)
    return quad, raw_q


def prepare_potential(
    system: ScattSystem,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    *,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    processes: int = 1,
    storage: StoragePath = None,
    memory_mb: float = 512.0,
    compression: CompressionMode = "fast",
    overwrite: bool = False,
) -> PotentialGrid:
    """Evaluate and cache the raw PES grid for any unified spin-resolved X + Y system."""
    basis = _require_system(system)
    mon_X, mon_Y = basis.monomer_X, basis.monomer_Y
    potential = _resolve_potential(system)
    quad, raw_q = _build_quadrature(mon_X, mon_Y, n_theta=n_theta, n_theta_X=n_theta_X, n_theta_Y=n_theta_Y, n_phi=n_phi)

    if basis.molecule_exchange and mon_X.is_diatom and mon_Y.is_diatom:
        validate_exchange_quadrature(
            mon_X.vib.grids, mon_Y.vib.grids, raw_q["cos_theta_X"], raw_q["cos_theta_Y"], raw_q["w_theta_X"], raw_q["w_theta_Y"]
        )

    bounds, steps, sectors, radial = _potential_radial_grid(boundaries, half_steps)
    coords, weights = _grid_metadata(mon_X, mon_Y, potential, raw_q)

    return build_potential_grid(
        bounds,
        steps,
        sectors,
        radial,
        _SCATTERING_TYPE,
        coords,
        weights,
        lambda batch: _evaluate_raw(mon_X, mon_Y, potential, batch, quad, molecule_exchange=basis.molecule_exchange, processes=processes),
        storage=storage,
        memory_mb=memory_mb,
        compression=compression,
        overwrite=overwrite,
    )


def build_hamiltonian(
    system: ScattSystem,
    *,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    potential_grid: PotentialGrid | None = None,
) -> ScattHamiltonian:
    """Build the unified BF scattering Hamiltonian for any X + Y spin-resolved system."""
    basis = _require_system(system)
    if system.reduced_mass is None or not np.isfinite(system.reduced_mass) or system.reduced_mass <= 0:
        raise ValueError("Spin-resolved Hamiltonian requires a positive finite collision reduced mass")

    mon_X, mon_Y = basis.monomer_X, basis.monomer_Y
    potential = _resolve_potential(system)

    if potential_grid is None:
        quad, raw_q = _build_quadrature(mon_X, mon_Y, n_theta=n_theta, n_theta_X=n_theta_X, n_theta_Y=n_theta_Y, n_phi=n_phi)
    else:
        if mon_X.is_atom and mon_Y.is_diatom:
            allowed_types: tuple[ScatteringType, ...] = (
                _SCATTERING_TYPE,
                ScatteringType.ATOM_DIATOM_ELECTRIC,
                ScatteringType.ATOM_DIATOM_MAGNETIC,
            )
        elif mon_X.is_diatom and mon_Y.is_diatom:
            allowed_types = (
                _SCATTERING_TYPE,
                ScatteringType.DIATOM_DIATOM_ELECTRIC,
                ScatteringType.DIATOM_DIATOM_MAGNETIC,
            )
        else:
            allowed_types = (_SCATTERING_TYPE,)
        if potential_grid.scattering_type not in allowed_types:
            _require_type(potential_grid, _SCATTERING_TYPE)
        quad, raw_q = _quadrature_from_potential_grid(potential_grid, mon_X, mon_Y, potential, molecule_exchange=basis.molecule_exchange)

    if basis.molecule_exchange and mon_X.is_diatom and mon_Y.is_diatom:
        validate_exchange_quadrature(
            mon_X.vib.grids, mon_Y.vib.grids, raw_q["cos_theta_X"], raw_q["cos_theta_Y"], raw_q["w_theta_X"], raw_q["w_theta_Y"]
        )

    spin_resolved = isinstance(potential, SpinResolvedPES)
    prepared = vmat.prepare_spin_vbasis(
        basis,
        quad,
        two_total_spins=potential.two_total_spins if spin_resolved else None,
        orbital_states=potential.orbital_states if spin_resolved else None,
    )

    # Optional V_ele_ele (§5.2)
    ele_ele_coeff = float(system.dd_ele_ele_coeff or 0.0)
    ele_ele_mat = ele_ele_coeff * vmat.dd_ele_ele_matrix(basis, quad, vbasis=prepared) if ele_ele_coeff != 0.0 else None

    # Optional V_ele_nuc (§5.4)
    dd_en_basis = None if system.dd_ele_nuc is None else dd_en.prepare(basis, system.dd_ele_nuc)
    if dd_en_basis is not None and potential_grid is not None and potential_grid.radial_points.size:
        dd_en_basis.evaluate(potential_grid.radial_points[:1])

    runtime = None
    angular = ()
    if system.interaction_terms:
        from pyticc.plugins import runtime

        kernels = tuple(("", "quadrature" if t.grid else "radial", t.operator) for t in system.interaction_terms)
        angular = runtime.prepare(runtime.ChannelContext(basis, quad, prepared), kernels)

    def coefficients(radial: float | NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
        return runtime.sample(system.interaction_terms, angular, radial) if runtime is not None else ()

    handles: dict[tuple[str, int], vmat.SpinVBasisDevice] = {}
    ele_ele_device: dict[tuple[str, int], jax.Array] = {}

    def raw(radial: float | NDArray[np.float64]) -> HamiltonianArray:
        if potential_grid is not None:
            return cast(HamiltonianArray, potential_grid.take(radial))
        return _evaluate_raw(mon_X, mon_Y, potential, radial, quad, molecule_exchange=basis.molecule_exchange)

    def interaction(radial: float | NDArray[np.float64]) -> HamiltonianArray:
        mat = vmat.contract_spin_vbasis(prepared, raw(radial))
        if ele_ele_mat is not None:
            mat = mat + ele_ele_mat / np.asarray(radial, dtype=np.float64)[..., None, None] ** 3
        if dd_en_basis is not None:
            mat = mat + dd_en_basis.evaluate(radial)
        if runtime is not None:
            mat = mat + runtime.contract(angular, coefficients(radial))
        return cast(HamiltonianArray, mat)

    def blocks(radial: NDArray[np.float64], selections: tuple[tuple[int, ...], ...]) -> tuple[HamiltonianArray, ...]:
        values = raw(radial)
        r3 = np.asarray(radial, dtype=np.float64)[:, None, None] ** 3
        weights = coefficients(radial)
        out: list[HamiltonianArray] = []
        for indices in selections:
            mat = vmat.contract_spin_vbasis(prepared, values, indices)
            if ele_ele_mat is not None:
                mat = mat + ele_ele_mat[np.ix_(indices, indices)] / r3
            if dd_en_basis is not None:
                mat = mat + dd_en_basis.evaluate(radial, indices)
            if runtime is not None:
                mat = mat + runtime.contract(angular, weights, indices)
            out.append(cast(HamiltonianArray, mat))
        return tuple(out)

    def device_blocks(radial: NDArray[np.float64], selections: tuple[tuple[int, ...], ...], device: JaxDevice) -> tuple[jax.Array, ...]:
        key = (device.platform, device.id)
        if key not in handles:
            handles[key] = vmat.device_spin_vbasis(prepared, device)
            if ele_ele_mat is not None:
                ele_ele_device[key] = jax.device_put(ele_ele_mat, device)
        values = raw(radial) if potential_grid is None else cast(HamiltonianArray | jax.Array, potential_grid.take_device(radial, device))
        r_dev = jax.device_put(np.asarray(radial, dtype=np.float64), device)
        weights = coefficients(radial)
        out: list[jax.Array] = []
        for indices in selections:
            mat = vmat.contract_spin_vbasis_device(prepared, handles[key], values, device, indices)
            if ele_ele_mat is not None:
                idx_dev = jax.device_put(np.asarray(indices, dtype=np.int64), device)
                mat = mat + ele_ele_device[key][idx_dev[:, None], idx_dev[None, :]] / r_dev[:, None, None] ** 3
            if dd_en_basis is not None:
                mat = mat + dd_en_basis.evaluate_device(radial, device, indices)
            if runtime is not None:
                mat = mat + runtime.contract(angular, weights, indices, device)
            out.append(mat)
        return tuple(out)

    grid_size = (prod(prepared.grid_shape) if prepared.grid_shape else 1) * (prod(prepared.electronic_shape) if spin_resolved else 1)
    grid_size += prod(prepared.grid_shape) * sum(t.grid for t in system.interaction_terms)
    return ScattHamiltonian(
        basis=basis,
        reduced_mass=system.reduced_mass,
        interaction=interaction,
        approx=system.approx,
        K_delta=system.K_delta,
        block_interaction=blocks,
        device_block_interaction=device_blocks,
        potential_grid_size=grid_size,
    )
