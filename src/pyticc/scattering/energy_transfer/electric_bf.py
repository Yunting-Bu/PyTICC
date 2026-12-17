"""Unified BF V^K preparation, contraction, and electric-field scattering driver (A+BC & AB+CD)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import prod
from numbers import Integral
from typing import cast

import jax
import numpy as np
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import gauss_legendre_dvr
from pyticc.basis.monomer.atom_electric_fs import AtomFSElectricBasis
from pyticc.basis.monomer.diatom_electric_fs import DiatomFSElectricBasis
from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature
from pyticc.matrix.interaction.spin_kernels import (
    SpinVBasis,
    SpinVBasisByKDevice,
    contract_spin_vbasis_by_K,
    contract_spin_vbasis_by_K_device,
    device_spin_vbasis_by_K,
    prepare_spin_vbasis,
)
from pyticc.pes.adiabatic import PESWrapper
from pyticc.pes.lambda_pes import LambdaPES
from pyticc.pes.molecule_exchange import validate_exchange_quadrature
from pyticc.pes.spin_resolved import SpinResolvedPES, as_spin_resolved_pes
from pyticc.scattering.energy_transfer.spin_resolved import (
    _build_quadrature,
    _evaluate_raw,
    _grid_metadata,
    _quadrature_from_potential_grid,
    validate_radial_grid_metadata,
)
from pyticc.scattering.hamiltonian import HamiltonianArray, ScattHamiltonian
from pyticc.scattering.potential import (
    CompressionMode,
    PotentialGrid,
    StoragePath,
    _potential_radial_grid,
    build_potential_grid,
)
from pyticc.spin.channel import SpinChannel, SpinChannelBasis
from pyticc.spin.electric_channel import FSElectricChannelBasis
from pyticc.spin.electric_transform import (
    ALabel,
    BFVKMatrices,
    ElectricTransformBasis,
    ElectricTransformDevice,
    assemble_dressed_potential,
    assemble_dressed_potential_device,
    build_electric_transform,
    device_electric_transform,
)
from pyticc.spin.monomer import SpinMonomerBasis
from pyticc.system import Approx, ScatteringType, ScattSystem


@dataclass(frozen=True)
class ElectricBFVBasis:
    """Prepared J/M/P-independent BF V^K contraction basis for one or more transforms."""

    a_labels: tuple[ALabel, ...]
    two_K: tuple[int, ...]
    k_slices: dict[int, slice]
    a_indices_by_K: dict[int, NDArray[np.intp]]
    quadrature: AngularQuadrature
    vbasis: SpinVBasis


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def resolve_electric_potential(
    potential: PESWrapper | LambdaPES | SpinResolvedPES,
    monomer_X: SpinMonomerBasis,
    monomer_Y: SpinMonomerBasis,
) -> PESWrapper | SpinResolvedPES:
    """Validate a scalar or matrix PES and promote a signed-Lambda PES."""
    if isinstance(potential, LambdaPES):
        resolved: PESWrapper | SpinResolvedPES = as_spin_resolved_pes(potential, monomer_X, monomer_Y)
    elif isinstance(potential, PESWrapper | SpinResolvedPES):
        resolved = potential
    else:
        raise TypeError("Electric-field scattering requires a PESWrapper, LambdaPES, or SpinResolvedPES")
    if isinstance(resolved, SpinResolvedPES):
        resolved.validate_monomers(monomer_X, monomer_Y)
    return resolved


def require_electric_system(
    system: ScattSystem,
) -> tuple[FSElectricChannelBasis, SpinMonomerBasis, SpinMonomerBasis, PESWrapper | SpinResolvedPES, ScatteringType]:
    """Validate an A+BC_electric or AB+CD_electric ScattSystem and return its unpacked components."""
    if not isinstance(system.monomer_Y, DiatomFSElectricBasis):
        raise TypeError("Electric-field scattering requires a DiatomFSElectricBasis as monomer_Y")
    if not isinstance(system.basis, FSElectricChannelBasis):
        raise TypeError("Electric-field channels must be prepared by build_ScattSystem")
    basis = system.basis

    if isinstance(system.monomer_X, DiatomFSElectricBasis):
        scattering_type = ScatteringType.DIATOM_DIATOM_ELECTRIC
        if basis.is_atom_diatom:
            raise TypeError("AB+CD_electric system cannot hold an atom-diatom channel basis")
        if basis.monomer_X is not system.monomer_X:
            raise ValueError("System and FSElectricChannelBasis must use the same field-dressed monomer_X object")
        mon_X = system.monomer_X.monomer
    elif isinstance(system.monomer_X, AtomFSElectricBasis):
        scattering_type = ScatteringType.ATOM_DIATOM_ELECTRIC
        if not basis.is_atom_diatom:
            raise TypeError("A+BC_electric system must hold an atom-diatom channel basis")
        if basis.monomer_X is not system.monomer_X or basis.monomer_X.monomer is not system.monomer_X.monomer:
            raise ValueError("System and FSElectricChannelBasis must use the same AtomFSElectricBasis object")
        mon_X = system.monomer_X.monomer
    elif isinstance(system.monomer_X, SpinMonomerBasis) and system.monomer_X.is_atom:
        scattering_type = ScatteringType.ATOM_DIATOM_ELECTRIC
        if not basis.is_atom_diatom:
            raise TypeError("A+BC_electric system must hold an atom-diatom channel basis")
        if basis.monomer_X.monomer is not system.monomer_X:
            raise ValueError("System and FSElectricChannelBasis must use the same field-free atom monomer object")
        mon_X = system.monomer_X
    else:
        raise TypeError("Electric-field scattering requires an atomic SpinMonomerBasis, AtomFSElectricBasis, or DiatomFSElectricBasis for monomer_X")

    label = scattering_type.value
    if basis.monomer_Y is not system.monomer_Y:
        raise ValueError("System and FSElectricChannelBasis must use the same field-dressed monomer_Y object")
    if system.two_M is None or basis.two_M != system.two_M:
        raise ValueError("System and FSElectricChannelBasis must have the same two_M")
    if basis.is_atom_diatom and (system.molecule_exchange != 0 or basis.molecule_exchange != 0):
        raise ValueError(f"{label} does not support molecule_exchange")
    if basis.molecule_exchange != system.molecule_exchange or basis.reflection_symmetry != system.reflection_symmetry:
        raise ValueError("System and FSElectricChannelBasis must have the same molecule_exchange and reflection_symmetry")
    if system.dd_ele_ele_coeff != 0.0:
        raise ValueError(f"{label} does not yet support dd_ele_ele_coeff")
    if system.approx is not Approx.EXACT:
        raise ValueError(f"{label} supports only exact coupled channels")
    if basis.n_channel == 0 and not (basis.molecule_exchange or basis.reflection_symmetry):
        raise ValueError(f"{label} requires at least one retained channel")
    if not isinstance(system.potential, PESWrapper | LambdaPES | SpinResolvedPES):
        raise TypeError(f"{label} requires a PESWrapper, LambdaPES, or SpinResolvedPES")
    mon_Y = system.monomer_Y.monomer
    potential = resolve_electric_potential(system.potential, mon_X, mon_Y)
    return basis, mon_X, mon_Y, potential, scattering_type


def resolve_bf_quadrature(
    monomer_X: SpinMonomerBasis,
    monomer_Y: SpinMonomerBasis,
    *,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    phi_full: bool = False,
) -> tuple[AngularQuadrature, dict[str, NDArray[np.float64]]]:
    """Build the geometry-specific BF quadrature and raw metadata arrays for X + Y."""
    both_diatom = monomer_X.is_diatom and monomer_Y.is_diatom
    if phi_full and not both_diatom:
        raise ValueError("phi_full is only valid for diatom-diatom five-dimensional grids")
    if monomer_X.is_atom and monomer_Y.is_diatom:
        n_theta = _positive_integer(n_theta, "n_theta")
        return _build_quadrature(monomer_X, monomer_Y, n_theta=n_theta)
    n_theta_X = _positive_integer(n_theta_X, "n_theta_X")
    n_theta_Y = _positive_integer(n_theta_Y, "n_theta_Y")
    n_phi = _positive_integer(n_phi, "n_phi")
    if both_diatom and phi_full:
        cos_X, w_X = gauss_legendre_dvr(-1.0, 1.0, n_theta_X)
        cos_Y, w_Y = gauss_legendre_dvr(-1.0, 1.0, n_theta_Y)
        phi, w_phi = gauss_legendre_dvr(0.0, 2.0 * np.pi, n_phi)
        quad = AngularQuadrature(
            theta_X=np.arccos(cos_X),
            theta_weights_X=w_X,
            theta_Y=np.arccos(cos_Y),
            theta_weights_Y=w_Y,
            phi=phi,
            phi_weights=w_phi,
        )
        return quad, {
            "cos_theta_X": cos_X,
            "w_theta_X": w_X,
            "cos_theta_Y": cos_Y,
            "w_theta_Y": w_Y,
            "phi": phi,
            "w_phi": w_phi,
        }
    return _build_quadrature(monomer_X, monomer_Y, n_theta_X=n_theta_X, n_theta_Y=n_theta_Y, n_phi=n_phi)


def resolve_electric_quadrature(
    potential_grid: PotentialGrid | None,
    monomer_X: SpinMonomerBasis,
    monomer_Y: SpinMonomerBasis,
    potential: PESWrapper | SpinResolvedPES,
    *,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    molecule_exchange: int = 0,
) -> AngularQuadrature:
    """Validate a shared 2D or 5D PotentialGrid (electric or SPIN_RESOLVED) and return quadrature."""
    is_atom_diatom = monomer_X.is_atom and monomer_Y.is_diatom
    if potential_grid is None:
        quad, raw_q = resolve_bf_quadrature(
            monomer_X,
            monomer_Y,
            n_theta=n_theta,
            n_theta_X=n_theta_X,
            n_theta_Y=n_theta_Y,
            n_phi=n_phi,
        )
    else:
        expected_type = ScatteringType.ATOM_DIATOM_ELECTRIC if is_atom_diatom else ScatteringType.DIATOM_DIATOM_ELECTRIC
        if potential_grid.scattering_type not in (expected_type, ScatteringType.SPIN_RESOLVED):
            raise TypeError(
                f"{expected_type.value} requires a {expected_type.value} or SPIN_RESOLVED PotentialGrid, "
                f"but got {potential_grid.scattering_type.value}"
            )
        quad, raw_q = _quadrature_from_potential_grid(
            potential_grid,
            monomer_X,
            monomer_Y,
            potential,
            molecule_exchange=molecule_exchange,
        )
    if molecule_exchange and not is_atom_diatom:
        validate_exchange_quadrature(
            monomer_X.vib.grids,
            monomer_Y.vib.grids,
            raw_q["cos_theta_X"],
            raw_q["cos_theta_Y"],
            raw_q["w_theta_X"],
            raw_q["w_theta_Y"],
        )
    return quad


def prepare_electric_bf_vbasis(
    transform: ElectricTransformBasis | Sequence[ElectricTransformBasis],
    potential: PESWrapper | LambdaPES | SpinResolvedPES,
    *,
    quadrature: AngularQuadrature | None = None,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    phi_full: bool = False,
) -> ElectricBFVBasis:
    r"""Prepare a minimal, J/M/P-independent SpinVBasis covering every needed (two_K, a)."""
    transforms = (transform,) if isinstance(transform, ElectricTransformBasis) else tuple(transform)
    if not transforms:
        raise ValueError("At least one electric transform is required")
    monomer_X, monomer_Y = transforms[0].monomer_X, transforms[0].monomer_Y
    if not isinstance(monomer_X, SpinMonomerBasis) or not isinstance(monomer_Y, SpinMonomerBasis):
        raise TypeError("BF V^K preparation requires two SpinMonomerBasis monomers")
    for item in transforms[1:]:
        if item.monomer_X is not monomer_X or item.monomer_Y is not monomer_Y:
            raise ValueError("All electric transforms must use the same field-free monomer objects")
    resolved = resolve_electric_potential(potential, monomer_X, monomer_Y)

    both_diatom = monomer_X.is_diatom and monomer_Y.is_diatom
    if quadrature is None:
        quad, _ = resolve_bf_quadrature(
            monomer_X,
            monomer_Y,
            n_theta=n_theta,
            n_theta_X=n_theta_X,
            n_theta_Y=n_theta_Y,
            n_phi=n_phi,
            phi_full=phi_full,
        )
    else:
        if phi_full and not both_diatom:
            raise ValueError("phi_full is only valid for diatom-diatom five-dimensional grids")
        quad = quadrature

    a_labels = tuple(sorted({label for item in transforms for label in item.a_labels}))
    a_map = {label: i for i, label in enumerate(a_labels)}
    by_k: dict[int, set[int]] = {}
    for item in transforms:
        for state in item.bf:
            by_k.setdefault(state.two_K, set()).add(a_map[state.a])

    helicities = tuple(sorted(by_k))
    channels: list[SpinChannel] = []
    k_slices: dict[int, slice] = {}
    a_indices_by_K: dict[int, NDArray[np.intp]] = {}
    offset = 0
    for two_K in helicities:
        indices = np.asarray(sorted(by_k[two_K]), dtype=np.intp)
        a_indices_by_K[two_K] = indices
        k_slices[two_K] = slice(offset, offset + indices.size)
        offset += indices.size
        for a_idx in indices:
            a = a_labels[int(a_idx)]
            channels.append(
                SpinChannel(
                    block_X=a.beta_X.block,
                    tau_X=a.beta_X.tau,
                    block_Y=a.beta_Y.block,
                    tau_Y=a.beta_Y.tau,
                    two_fXY=a.two_fXY,
                    two_K=two_K,
                    E_int=0.0,
                )
            )

    minimal_basis = SpinChannelBasis(tuple(channels), monomer_X, monomer_Y, two_J=0, system_parity=1)
    spin_resolved = isinstance(resolved, SpinResolvedPES)
    vbasis = prepare_spin_vbasis(
        minimal_basis,
        quad,
        two_total_spins=resolved.two_total_spins if spin_resolved else None,
        orbital_states=resolved.orbital_states if spin_resolved else None,
        reflect_orbitals=(not phi_full) if both_diatom else False,
    )
    return ElectricBFVBasis(
        a_labels=a_labels,
        two_K=helicities,
        k_slices=k_slices,
        a_indices_by_K=a_indices_by_K,
        quadrature=quad,
        vbasis=vbasis,
    )


def electric_vbasis_grid_metrics(
    bf_vbasis: ElectricBFVBasis,
    *,
    is_real_pes: bool = False,
) -> tuple[int, int]:
    """Return (potential_grid_size, interaction_itemsize) for window memory planning."""
    vbasis = bf_vbasis.vbasis
    grid_size = prod(vbasis.grid_shape) if vbasis.grid_shape else 1
    if not vbasis.scalar:
        grid_size *= prod(vbasis.electronic_shape)
    if vbasis.scalar:
        interaction_itemsize = 8
    elif is_real_pes and vbasis.projectors is not None:
        is_real_amps = not any(np.iscomplexobj(a) for ch in vbasis.amplitudes for a in ch.values())
        is_real_proj = bool(np.all(vbasis.projectors.imag == 0.0))
        interaction_itemsize = 8 if (is_real_amps and is_real_proj) else 16
    else:
        interaction_itemsize = 16
    return grid_size, interaction_itemsize


def contract_electric_bf_vk(
    bf_vbasis: ElectricBFVBasis,
    raw_potential: NDArray[np.float64] | NDArray[np.complex128],
) -> BFVKMatrices:
    """Contract one raw PES batch into compact per-two_K BF V^K blocks."""
    matrices = contract_spin_vbasis_by_K(bf_vbasis.vbasis, raw_potential, bf_vbasis.k_slices)
    basis = bf_vbasis.vbasis.basis
    return BFVKMatrices(
        bf_vbasis.a_labels,
        bf_vbasis.two_K,
        matrices,
        bf_vbasis.a_indices_by_K,
        monomer_X=basis.monomer_X,
        monomer_Y=basis.monomer_Y,
    )


def extract_bf_vk(
    transform: ElectricTransformBasis,
    potential: PESWrapper | LambdaPES | SpinResolvedPES,
    radial: Sequence[float] | NDArray[np.float64],
    *,
    quadrature: AngularQuadrature | None = None,
    n_theta: int = 24,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    phi_full: bool = False,
    processes: int = 1,
) -> BFVKMatrices:
    """Prepare the BF V^K basis, evaluate the raw PES grid once, and contract V^K blocks."""
    radial_values = np.asarray(radial, dtype=np.float64)
    if radial_values.ndim != 1 or radial_values.size == 0:
        raise ValueError("radial must be a nonempty one-dimensional array")
    resolved = resolve_electric_potential(potential, transform.monomer_X, transform.monomer_Y)
    bf_vbasis = prepare_electric_bf_vbasis(
        transform,
        resolved,
        quadrature=quadrature,
        n_theta=n_theta,
        n_theta_X=n_theta_X,
        n_theta_Y=n_theta_Y,
        n_phi=n_phi,
        phi_full=phi_full,
    )
    raw = _evaluate_raw(
        transform.monomer_X,
        transform.monomer_Y,
        resolved,
        radial_values,
        bf_vbasis.quadrature,
        molecule_exchange=0,
        processes=processes,
    )
    return contract_electric_bf_vk(bf_vbasis, raw)


def build_electric_hamiltonian(
    system: ScattSystem,
    channels: FSElectricChannelBasis,
    potential: PESWrapper | SpinResolvedPES,
    quadrature: AngularQuadrature,
    *,
    evaluate_raw: Callable[[NDArray[np.float64]], HamiltonianArray],
    potential_grid: PotentialGrid | None = None,
) -> ScattHamiltonian:
    """Build a fixed-M field-dressed SF Hamiltonian from shared BF V^K assembly."""
    if system.reduced_mass is None or not np.isfinite(system.reduced_mass) or system.reduced_mass <= 0.0:
        raise ValueError("Electric-field Hamiltonian requires a positive finite collision reduced mass")
    if channels.n_channel == 0:

        def empty_interaction(radial: float | NDArray[np.float64]) -> NDArray[np.float64]:
            r_arr = np.asarray(radial, dtype=np.float64)
            return np.empty((0, 0), dtype=np.float64) if r_arr.ndim == 0 else np.empty((r_arr.size, 0, 0), dtype=np.float64)

        return ScattHamiltonian(basis=channels, reduced_mass=system.reduced_mass, interaction=empty_interaction, approx=Approx.EXACT)

    transform = build_electric_transform(channels.monomer_X.monomer, channels.monomer_Y.monomer, channels)
    bf_vbasis = prepare_electric_bf_vbasis(transform, potential, quadrature=quadrature)
    is_real_pes = (
        isinstance(system.potential, PESWrapper | LambdaPES)
        or (potential_grid is not None and not np.issubdtype(potential_grid.values.dtype, np.complexfloating))
    )
    grid_size, interaction_itemsize = electric_vbasis_grid_metrics(bf_vbasis, is_real_pes=is_real_pes)
    vbasis_handles: dict[tuple[str, int], SpinVBasisByKDevice] = {}
    transform_handles: dict[tuple[str, int], ElectricTransformDevice] = {}

    def raw_values(points: NDArray[np.float64]) -> NDArray[np.float64] | NDArray[np.complex128]:
        if potential_grid is not None:
            return cast(NDArray[np.float64] | NDArray[np.complex128], np.asarray(potential_grid.take(points)))
        return cast(NDArray[np.float64] | NDArray[np.complex128], np.asarray(evaluate_raw(points)))

    def interaction(radial: float | NDArray[np.float64]) -> NDArray[np.float64] | NDArray[np.complex128]:
        radial_array = np.asarray(radial, dtype=np.float64)
        scalar = radial_array.ndim == 0
        points = np.atleast_1d(radial_array)
        vk = contract_electric_bf_vk(bf_vbasis, raw_values(points))
        vd = assemble_dressed_potential(transform, vk)
        return vd[0] if scalar else vd

    def device_blocks(
        radial: NDArray[np.float64],
        selections: tuple[tuple[int, ...], ...],
        device: JaxDevice,
    ) -> tuple[jax.Array, ...]:
        key = (device.platform, device.id)
        if key not in vbasis_handles:
            vbasis_handles[key] = device_spin_vbasis_by_K(bf_vbasis.vbasis, bf_vbasis.k_slices, device)
            transform_handles[key] = device_electric_transform(transform, bf_vbasis.a_indices_by_K, device)
        values = (
            raw_values(radial)
            if potential_grid is None
            else cast(NDArray[np.float64] | NDArray[np.complex128] | jax.Array, potential_grid.take_device(radial, device))
        )
        vk_dev = contract_spin_vbasis_by_K_device(bf_vbasis.vbasis, vbasis_handles[key], values, device)
        del values
        vd_dev = assemble_dressed_potential_device(transform_handles[key], vk_dev, device)
        del vk_dev
        full_indices = tuple(range(channels.n_channel))
        if len(selections) == 1 and selections[0] == full_indices:
            return (vd_dev,)
        out: list[jax.Array] = []
        for indices in selections:
            idx_dev = jax.device_put(np.asarray(indices, dtype=np.int64), device)
            out.append(vd_dev[:, idx_dev[:, None], idx_dev[None, :]])
        return tuple(out)

    return ScattHamiltonian(
        basis=channels,
        reduced_mass=system.reduced_mass,
        interaction=interaction,
        approx=Approx.EXACT,
        device_block_interaction=device_blocks,
        potential_grid_size=grid_size,
        interaction_itemsize=interaction_itemsize,
    )


def validate_cached_grid(system: ScattSystem, grid: PotentialGrid, **orders: int) -> None:
    """Require cached electronic axes, PODVR and angular rules to match a fresh preparation."""
    basis, x, y, pes, _ = require_electric_system(system)
    _, raw = resolve_bf_quadrature(x, y, **orders)
    coordinates, weights = _grid_metadata(x, y, pes, raw)
    resolve_electric_quadrature(grid, x, y, pes, molecule_exchange=basis.molecule_exchange)
    for name, values in coordinates:
        grid.require_axis(name, values)
    for name, values in weights:
        grid.require_axis(name, values, weight=True)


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
    """Evaluate and cache the raw 2D (A+BC_electric) or 5D (AB+CD_electric) PES grid."""
    basis, mon_X, mon_Y, potential, scattering_type = require_electric_system(system)
    quad, raw_q = resolve_bf_quadrature(
        mon_X,
        mon_Y,
        n_theta=n_theta,
        n_theta_X=n_theta_X,
        n_theta_Y=n_theta_Y,
        n_phi=n_phi,
    )
    if basis.molecule_exchange:
        validate_exchange_quadrature(
            mon_X.vib.grids,
            mon_Y.vib.grids,
            raw_q["cos_theta_X"],
            raw_q["cos_theta_Y"],
            raw_q["w_theta_X"],
            raw_q["w_theta_Y"],
        )

    bounds, steps, sectors, radial = _potential_radial_grid(boundaries, half_steps)
    coords, weights = _grid_metadata(mon_X, mon_Y, potential, raw_q)
    return build_potential_grid(
        bounds,
        steps,
        sectors,
        radial,
        scattering_type,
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
    """Build the fixed-M field-dressed SF Hamiltonian for A+BC_electric or AB+CD_electric."""
    channels, mon_X, mon_Y, potential, _ = require_electric_system(system)
    quad = resolve_electric_quadrature(
        potential_grid,
        mon_X,
        mon_Y,
        potential,
        n_theta=n_theta,
        n_theta_X=n_theta_X,
        n_theta_Y=n_theta_Y,
        n_phi=n_phi,
        molecule_exchange=channels.molecule_exchange,
    )
    return build_electric_hamiltonian(
        system,
        channels,
        potential,
        quad,
        evaluate_raw=lambda points: _evaluate_raw(
            mon_X,
            mon_Y,
            potential,
            points,
            quad,
            molecule_exchange=channels.molecule_exchange,
        ),
        potential_grid=potential_grid,
    )


__all__ = [
    "ElectricBFVBasis",
    "build_electric_hamiltonian",
    "build_hamiltonian",
    "contract_electric_bf_vk",
    "electric_vbasis_grid_metrics",
    "extract_bf_vk",
    "prepare_electric_bf_vbasis",
    "prepare_potential",
    "require_electric_system",
    "resolve_bf_quadrature",
    "resolve_electric_potential",
    "resolve_electric_quadrature",
    "validate_radial_grid_metadata",
]
