"""Exact 2+2 hyperfine scattering with ordinary nuclear-identity PES operators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import prod
from typing import cast

import jax
import numpy as np
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import gauss_legendre_dvr
from pyticc.hyperfine_structure import HFSDiatomDiatomBasis, HFSMonomerBasis
from pyticc.matrix.interaction import dd_ele_nuc as dd
from pyticc.matrix.interaction import hfs_diatom_diatom as vmat
from pyticc.pes.adiabatic import PESWrapper, get_Vgrid_diatom_diatom
from pyticc.pes.molecule_exchange import validate_exchange_potential, validate_exchange_quadrature
from pyticc.pes.spin_resolved_diatom_diatom import SpinResolvedDiatomDiatomPES, get_spin_resolved_grid_diatom_diatom
from pyticc.scattering.energy_transfer.fine_structure_diatom_diatom import _project_exchange, _spin_coordinates
from pyticc.scattering.hamiltonian import HamiltonianArray, ScattHamiltonian
from pyticc.scattering.potential import PotentialGrid, _potential_radial_grid, _require_type
from pyticc.system import Approx, ScatteringType, ScattSystem

_SCATTERING_TYPE = ScatteringType.DIATOM_DIATOM_HYPERFINE


def _require_system(system: ScattSystem) -> HFSDiatomDiatomBasis:
    """Validate the exact HFS model and return its prepared channel basis."""
    if not isinstance(system.monomer_X, HFSMonomerBasis) or not isinstance(system.monomer_Y, HFSMonomerBasis):
        raise TypeError("Hyperfine diatom-diatom scattering requires two HFSMonomerBasis monomers")
    if not isinstance(system.potential, PESWrapper | SpinResolvedDiatomDiatomPES):
        raise TypeError("Hyperfine diatom-diatom scattering requires a scalar or spin-resolved PES")
    if not isinstance(system.basis, HFSDiatomDiatomBasis):
        raise TypeError("Hyperfine channels must be prepared by build_ScattSystem")
    basis = system.basis
    if basis.molecule_exchange and system.dd_ele_nuc is not None and system.dd_ele_nuc.monomer_X != system.dd_ele_nuc.monomer_Y:
        raise ValueError("Complete-molecule exchange requires identical DDMonomer inputs for X,Y")
    if system.approx is not Approx.EXACT:
        raise ValueError("Hyperfine scattering currently requires exact CC with complete K ladders")
    if system.dd_ele_ele_coeff != 0.0:
        raise ValueError("dd_ele_ele is not implemented for hyperfine scattering")
    if basis.monomer_X is not system.monomer_X or basis.monomer_Y is not system.monomer_Y:
        raise ValueError("System and HFS channel basis must use the same monomer objects")
    if basis.molecule_exchange != system.molecule_exchange or basis.two_J != system.two_J or basis.system_parity != system.system_parity:
        raise ValueError("System and HFS basis must have the same J, P and molecule_exchange")
    return basis


def _quadrature(n_theta_X: int, n_theta_Y: int, n_phi: int) -> tuple[NDArray[np.float64], ...]:
    """Return cos(theta_X),w_X,cos(theta_Y),w_Y,phi,w_phi with phi in [0,pi]."""
    x, wx = gauss_legendre_dvr(-1.0, 1.0, n_theta_X)
    y, wy = gauss_legendre_dvr(-1.0, 1.0, n_theta_Y)
    phi, wp = gauss_legendre_dvr(0.0, np.pi, n_phi)
    return x, wx, y, wy, phi, wp


def _grid(
    system: ScattSystem,
    radial: float | Sequence[float] | NDArray[np.float64],
    quadrature: tuple[NDArray[np.float64], ...],
    *,
    processes: int = 1,
) -> HamiltonianArray:
    """Evaluate ordinary raw PES values in the existing FS electronic frame."""
    x, _, y, _, phi, _ = quadrature
    basis = cast(HFSDiatomDiatomBasis, system.basis)
    grids_X, grids_Y = basis.monomer_X.vib.grids, basis.monomer_Y.vib.grids
    if isinstance(system.potential, PESWrapper):
        values = get_Vgrid_diatom_diatom(system.potential, radial, grids_X, grids_Y, np.arccos(x), np.arccos(y), phi, processes=processes)
        if basis.molecule_exchange:
            validate_exchange_potential(values)
        return values
    return get_spin_resolved_grid_diatom_diatom(
        cast(SpinResolvedDiatomDiatomPES, system.potential), radial, grids_X, grids_Y, np.arccos(x), np.arccos(y), phi, processes=processes
    )


def _validate_exchange_grid(basis: HFSDiatomDiatomBasis, quadrature: tuple[NDArray[np.float64], ...]) -> None:
    """Require symmetric geometric quadrature for complete-molecule exchange."""
    if basis.molecule_exchange:
        x, wx, y, wy, _, _ = quadrature
        validate_exchange_quadrature(basis.monomer_X.vib.grids, basis.monomer_Y.vib.grids, x, y, wx, wy)


def prepare_potential(
    system: ScattSystem,
    boundaries: Sequence[float],
    half_steps: Sequence[float],
    *,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    processes: int = 1,
) -> PotentialGrid:
    """Cache an ordinary scalar/electronic PES for exact 2+2 HFS scattering.

    Inputs:
        system: ScattSystem - prepared fixed-(J,P) HFS system
        boundaries, half_steps: sequences - propagation interval endpoints and
            nominal half-steps in bohr
        n_theta_X, n_theta_Y, n_phi: int - Gaussian angular quadrature sizes;
            integration measures are dcos(theta_X), dcos(theta_Y), dphi
        processes: int - number of PES workers

    Returns:
        grid: PotentialGrid - raw Hartree PES with leading radial axis; internal
            axes (r_X,r_Y,theta_X,theta_Y,phi), followed by electronic axes
            (S,orbital_bra,orbital_ket) for a spin-resolved PES
    """
    basis = _require_system(system)
    quadrature = _quadrature(n_theta_X, n_theta_Y, n_phi)
    _validate_exchange_grid(basis, quadrature)
    bounds, steps, sectors, radial = _potential_radial_grid(boundaries, half_steps)
    x, wx, y, wy, phi, wp = quadrature
    coordinates = (("r_X", basis.monomer_X.vib.grids), ("r_Y", basis.monomer_Y.vib.grids), ("cos_theta_X", x), ("cos_theta_Y", y), ("phi", phi))
    if isinstance(system.potential, SpinResolvedDiatomDiatomPES):
        coordinates += _spin_coordinates(system.potential)
    return PotentialGrid(
        boundaries=bounds,
        half_steps=steps,
        sectors=sectors,
        radial_points=radial,
        scattering_type=_SCATTERING_TYPE,
        coordinates=coordinates,
        weights=(("theta_X", wx), ("theta_Y", wy), ("phi", wp)),
        values=_grid(system, radial, quadrature, processes=processes),
    )


def build_hamiltonian(
    system: ScattSystem,
    *,
    n_theta_X: int = 15,
    n_theta_Y: int = 15,
    n_phi: int = 12,
    potential_grid: PotentialGrid | None = None,
) -> ScattHamiltonian:
    r"""Build an exact full-Coriolis HFS Hamiltonian around an ordinary PES.

    Formula:
        H_cd(R)=delta_cd E_c + U_cd/(2 mu_R R^2) + V_cd(R),
        U_cd=<c|(J-f12)^2|d>, V_cd=<c|V_el tensor 1_nuclear|d>.
        c,d are normalized parity-adapted BF channels
        (v_X,f_X,tau_X,epsilon_X;v_Y,f_Y,tau_Y,epsilon_Y;f12,K;J,P).
        tau labels monomer energy eigenlevels, epsilon their parities and P
        the total parity. j_X,I_X,j_Y,I_Y may mix within each eigenlevel.
        All allowed K>=0 are retained, including every Coriolis coupling.
        mu_R is collision reduced mass in electron masses, R in bohr,
        angular momenta in hbar, U dimensionless, and H,E,V in Hartree.
        The ordinary PES kernel contracts the complete primitive monomer
        coefficients and sums matching nuclear projections internally.
        Optional dd_ele_nuc adds the complete analytic point-ele/nuc DD to
        V before projection; no FC term is included. Nuclear-changing DD
        terms do not use the ordinary-PES nuclear-spectator restriction.

        For complete-molecule exchange eta=+/-1, compute the labeled-source
        matrix M, verify E.T M E=M and project V_eta=T_eta.T M T_eta.
        E is the exchange involution and T_eta the normalized real source
        expansion stored by the basis. Source indices are never replaced
        by adapted-channel positions before this projection.

    Inputs:
        system: ScattSystem - two HFS monomers, channels, PES and reduced mass
        n_theta_X, n_theta_Y, n_phi: int - Gaussian sizes for an uncached PES
        potential_grid: PotentialGrid | None - cached raw PES; electronic axis
            order and both monomer radial grids must match the current model

    Returns:
        hamiltonian: ScattHamiltonian - exact CC operator, bra row/ket column
            in the supplied HFS basis; supports host and JAX contractions
    """
    basis = _require_system(system)
    if system.reduced_mass is None or not np.isfinite(system.reduced_mass) or system.reduced_mass <= 0:
        raise ValueError("Hyperfine diatom-diatom Hamiltonian requires a positive finite collision reduced mass")
    if potential_grid is None:
        quadrature = _quadrature(n_theta_X, n_theta_Y, n_phi)
    else:
        _require_type(potential_grid, _SCATTERING_TYPE)
        quadrature = (
            potential_grid.coordinate("cos_theta_X"),
            potential_grid.weight("theta_X"),
            potential_grid.coordinate("cos_theta_Y"),
            potential_grid.weight("theta_Y"),
            potential_grid.coordinate("phi"),
            potential_grid.weight("phi"),
        )
        for name, expected in (("r_X", basis.monomer_X.vib.grids), ("r_Y", basis.monomer_Y.vib.grids)):
            actual = potential_grid.coordinate(name)
            if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0.0, atol=1e-14):
                raise ValueError("Cached HFS radial grids must match the monomer vibration grids")
        if isinstance(system.potential, SpinResolvedDiatomDiatomPES):
            for name, expected in _spin_coordinates(system.potential):
                if not np.array_equal(potential_grid.coordinate(name), expected):
                    raise ValueError("Cached HFS electronic-axis order does not match the PES")
        elif basis.molecule_exchange:
            validate_exchange_potential(cast(NDArray[np.float64], potential_grid.values))
    _validate_exchange_grid(basis, quadrature)
    x, wx, y, wy, phi, wp = quadrature
    source = basis if basis.exchange is None else replace(basis, channels=basis.exchange.source_channels, exchange=None)
    options = {}
    if isinstance(system.potential, SpinResolvedDiatomDiatomPES):
        options = dict(two_total_spins=system.potential.two_total_spins, orbital_states=system.potential.orbital_states)
    prepared = vmat.prepare(source, np.arccos(x), wx, np.arccos(y), wy, phi, wp, **options)
    handles: dict[tuple[str, int], vmat.HFSDiatomDiatomVBasisDevice] = {}
    dd_basis = None if system.dd_ele_nuc is None else dd.prepare(source, system.dd_ele_nuc)
    if dd_basis is not None and potential_grid is not None:
        dd_basis.evaluate(potential_grid.radial_points[:1])

    def raw(radial: float | NDArray[np.float64]) -> HamiltonianArray:
        return cast(HamiltonianArray, potential_grid.take(radial)) if potential_grid is not None else _grid(system, radial, quadrature)

    def interaction(radial: float | NDArray[np.float64]) -> HamiltonianArray:
        matrix = vmat.contract(prepared, raw(radial))
        if dd_basis is not None:
            matrix = matrix + dd_basis.evaluate(radial)
        return cast(HamiltonianArray, _project_exchange(basis, matrix))

    def blocks(radial: NDArray[np.float64], selections: tuple[tuple[int, ...], ...]) -> tuple[HamiltonianArray, ...]:
        values = raw(radial)
        if basis.exchange is None:
            return tuple(
                vmat.contract(prepared, values, indices) + (0.0 if dd_basis is None else dd_basis.evaluate(radial, indices)) for indices in selections
            )
        matrix = vmat.contract(prepared, values)
        if dd_basis is not None:
            matrix = matrix + dd_basis.evaluate(radial)
        return tuple(cast(HamiltonianArray, _project_exchange(basis, matrix, indices)) for indices in selections)

    def device_blocks(radial: NDArray[np.float64], selections: tuple[tuple[int, ...], ...], device: JaxDevice) -> tuple[jax.Array, ...]:
        key = (device.platform, device.id)
        if key not in handles:
            handles[key] = vmat.device_basis(prepared, device)
        values = raw(radial)
        if basis.exchange is None:
            return tuple(
                vmat.contract_device(prepared, handles[key], values, device, indices)
                + (0.0 if dd_basis is None else dd_basis.evaluate_device(radial, device, indices))
                for indices in selections
            )
        matrix = vmat.contract_device(prepared, handles[key], values, device)
        if dd_basis is not None:
            matrix = matrix + dd_basis.evaluate_device(radial, device)
        return tuple(cast(jax.Array, _project_exchange(basis, matrix, indices)) for indices in selections)

    return ScattHamiltonian(
        basis=basis,
        reduced_mass=system.reduced_mass,
        interaction=interaction,
        block_interaction=blocks,
        device_block_interaction=device_blocks,
        potential_grid_size=prod(prepared.grid_shape) * (prod(prepared.backend.electronic_shape) if options else 1),
    )
