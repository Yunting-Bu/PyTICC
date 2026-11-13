"""Hyperfine rotor amplitudes with analytic recoupling and nuclear spectators."""

from functools import cache
from math import prod, sqrt

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.angle import clebsch_gordan_half
from pyticc.hyperfine_structure.diatom_diatom import HFSDiatomDiatomBasis
from pyticc.hyperfine_structure.tensors import _w9
from pyticc.matrix.interaction.fs_diatom_diatom import ElectronicKey, _angular_amplitude

AngularGrid = tuple[NDArray[np.float64], ...]
AngularCache = dict[tuple[int, ...], NDArray[np.complex128]]


@cache
def _recouplings(two_j_X: int, two_I_X: int, two_f_X: int, two_j_Y: int, two_I_Y: int, two_f_Y: int, two_f12: int) -> tuple:
    r"""Return the analytic primitive-pair recoupling without magnetic projections.

    Formula:
        <[(j_X j_Y)j12,(I_X I_Y)I12]f12|
          [(j_X I_X)f_X,(j_Y I_Y)f_Y]f12>
          =sqrt[(2f_X+1)(2f_Y+1)(2j12+1)(2I12+1)]
           {j_X I_X f_X;j_Y I_Y f_Y;j12 I12 f12}.
        These are overlaps of normalized Condon--Shortley coupled states;
        j12 and I12 span their triangle-allowed values with j12+I12->f12.
        All angular momenta are in hbar units and input labels are doubled.

    Inputs:
        two_j_X,two_j_Y: int - twice primitive rovibronic angular momenta
        two_I_X,two_I_Y: int - twice total nuclear spins
        two_f_X,two_f_Y,two_f12: int - twice monomer and pair total momenta

    Returns:
        terms: tuple - nonzero (2j12,2I12,real dimensionless overlap) entries
    """
    terms = []
    for two_j12 in range(abs(two_j_X - two_j_Y), two_j_X + two_j_Y + 1, 2):
        for two_I12 in range(abs(two_I_X - two_I_Y), two_I_X + two_I_Y + 1, 2):
            if not abs(two_j12 - two_I12) <= two_f12 <= two_j12 + two_I12:
                continue
            coefficient = sqrt((two_f_X + 1) * (two_f_Y + 1) * (two_j12 + 1) * (two_I12 + 1)) * _w9(
                two_j_X, two_I_X, two_f_X, two_j_Y, two_I_Y, two_f_Y, two_j12, two_I12, two_f12
            )
            if coefficient != 0:
                terms.append((two_j12, two_I12, coefficient))
    return tuple(terms)


def _angular_amplitudes(
    two_j_X: int,
    two_omega_X: int,
    two_I_X: int,
    two_f_X: int,
    two_j_Y: int,
    two_omega_Y: int,
    two_I_Y: int,
    two_f_Y: int,
    two_f12: int,
    two_K: int,
    quadrature: AngularGrid,
    rotor_cache: AngularCache,
) -> dict[tuple[int, int], NDArray[np.complex128]]:
    r"""Recouple weighted rotor amplitudes into fixed-f hyperfine channels.

    Formula:
        R(j12,I12)=sqrt[(2f_X+1)(2f_Y+1)(2j12+1)(2I12+1)]
          {j_X I_X f_X; j_Y I_Y f_Y; j12 I12 f12},

        A_(M_X,M_Y)=sum_(j12,I12) R(j12,I12)
          <I_X M_X,I_Y M_Y|I12 M_I> <j12 k,I12 M_I|f12 K>
          A_rot(j_X,Omega_X,j_Y,Omega_Y,j12,k),
        M_I=M_X+M_Y, k=K-M_I.

        All angular momenta are in hbar units; input integers are doubled.
        A_rot contains sqrt(w_X w_Y w_phi), normalized reduced Wigner
        d functions sqrt[(2j+1)/2]d^j_(m,Omega), and exp(i m_X phi).
        Its internal sum couples j_X and j_Y to j12,k. Nuclear states
        |I_X M_X>|I_Y M_Y> are orthonormal BF spectators; their projections
        are contraction indices, never additional propagated channels.
        The internal angular gauge follows the existing FS kernel: X has
        Euler angles (phi,theta_X,0), Y has (0,theta_Y,0), and BF z||R.

    Inputs:
        two_j_X, two_j_Y: int - twice rovibronic angular momenta
        two_omega_X, two_omega_Y: int - twice molecular-axis projections
        two_I_X, two_I_Y: int - twice total nuclear spins in this primitive
        two_f_X, two_f_Y: int - twice conserved monomer total angular momenta
        two_f12, two_K: int - twice coupled f12 and its nonnegative BF projection
        quadrature: tuple - theta_X,w_X,theta_Y,w_Y,phi,w_phi arrays;
            radians and dimensionless Gaussian weights, phi on [0,pi]
        rotor_cache: dict - caller-owned weighted-rotor cache, indexed by
            (2j_X,2Omega_X,2j_Y,2Omega_Y,2j12,2k), including signed k

    Returns:
        amplitudes: dict - (2M_X,2M_Y) to dimensionless complex arrays,
            shape (n_theta_X,n_theta_Y,n_phi), including quadrature weights
    """
    recouplings = _recouplings(two_j_X, two_I_X, two_f_X, two_j_Y, two_I_Y, two_f_Y, two_f12)
    amplitudes = {}
    for two_M_X in range(-two_I_X, two_I_X + 1, 2):
        for two_M_Y in range(-two_I_Y, two_I_Y + 1, 2):
            two_M_I = two_M_X + two_M_Y
            two_k = two_K - two_M_I
            value = None
            for two_j12, two_I12, recoupling in recouplings:
                if abs(two_k) > two_j12 or abs(two_M_I) > two_I12:
                    continue
                coefficient = recoupling * clebsch_gordan_half(two_I_X, two_M_X, two_I_Y, two_M_Y, two_I12)
                coefficient *= clebsch_gordan_half(two_j12, two_k, two_I12, two_M_I, two_f12)
                if coefficient == 0:
                    continue
                key = (two_j_X, two_omega_X, two_j_Y, two_omega_Y, two_j12, two_k)
                if key not in rotor_cache:
                    rotor_cache[key] = _angular_amplitude(*key, *quadrature)
                contribution = coefficient * rotor_cache[key]
                value = contribution if value is None else value + contribution
            if value is not None:
                amplitudes[two_M_X, two_M_Y] = value
    return amplitudes


def _primitive_amplitudes(basis: HFSDiatomDiatomBasis, quadrature: AngularGrid) -> tuple:
    r"""Compose exact monomer eigenvectors, nuclear spectators, and molecule exchange.

    Formula:
        A[c,e,n](g)=sum_(a_X,a_Y) X_X[a_X,tau_X] X_Y[a_Y,tau_Y]
          chi_(v_X)(r_X) chi_(v_Y)(r_Y) A_ang[a_X,a_Y;n](g),
        X_i=block_i.transform @ block_i.coefficients.
        e=(2Lambda_X,2Sigma_X,2Lambda_Y,2Sigma_Y),
        n=(2I_X,2M_X,2I_Y,2M_Y). Angular weights are inside A_ang;
        radial PODVR wavefunctions already contain their discrete weights.
        For whole-molecule exchange use A_adapted=A_labeled T_eta. Monomer
        epsilon and channel P were imposed once upstream; no second parity
        normalization or nuclear statistical weights are applied here.

    Inputs:
        basis: HFSDiatomDiatomBasis - normalized fixed-(J,P) BF channels
        quadrature: tuple - theta_X,w_X,theta_Y,w_Y,phi,w_phi arrays

    Returns:
        grid_shape: tuple - sizes (r_X,r_Y,theta_X,theta_Y,phi)
        amplitudes: list[dict] - one dictionary per channel; eight-entry
            (e,n) key, weighted dimensionless complex arrays (n_grid,)
    """
    vib_X, vib_Y = basis.monomer_X.vib, basis.monomer_Y.vib
    grid_shape = (vib_X.grids.size, vib_Y.grids.size, quadrature[0].size, quadrature[2].size, quadrature[4].size)
    n_grid = prod(grid_shape)
    rotor_cache: AngularCache = {}
    angular_cache = {}
    amplitudes: list[dict[ElectronicKey, NDArray[np.complex128]]] = []
    source = basis.channels if basis.exchange is None else basis.exchange.source_channels
    for channel in source:
        block_X, block_Y = basis.monomer_X.blocks[channel.block_X], basis.monomer_Y.blocks[channel.block_Y]
        coefficients_X = block_X.primitive_coefficients[:, channel.tau_X]
        coefficients_Y = block_Y.primitive_coefficients[:, channel.tau_Y]
        combined: dict[ElectronicKey, NDArray[np.complex128]] = {}
        for primitive_X, coefficient_X in zip(block_X.primitive_states, coefficients_X, strict=True):
            if coefficient_X == 0:
                continue
            state_X = primitive_X.fs_state
            for primitive_Y, coefficient_Y in zip(block_Y.primitive_states, coefficients_Y, strict=True):
                coefficient = coefficient_X * coefficient_Y
                if coefficient == 0:
                    continue
                state_Y = primitive_Y.fs_state
                angular_key = (
                    state_X.two_j,
                    state_X.two_omega,
                    primitive_X.two_I,
                    block_X.two_f,
                    state_Y.two_j,
                    state_Y.two_omega,
                    primitive_Y.two_I,
                    block_Y.two_f,
                    channel.two_f12,
                    channel.two_K,
                )
                if angular_key not in angular_cache:
                    angular_cache[angular_key] = _angular_amplitudes(*angular_key, quadrature, rotor_cache)
                radial = np.multiply.outer(vib_X.wavefunctions[:, state_X.v], vib_Y.wavefunctions[:, state_Y.v])
                electronic = (state_X.two_lambda, state_X.two_sigma, state_Y.two_lambda, state_Y.two_sigma)
                for (two_M_X, two_M_Y), angular in angular_cache[angular_key].items():
                    key = (*electronic, primitive_X.two_I, two_M_X, primitive_Y.two_I, two_M_Y)
                    value = coefficient * (radial[:, :, None, None, None] * angular[None, None]).reshape(n_grid)
                    combined[key] = combined[key] + value if key in combined else value
        amplitudes.append(combined)
    if basis.exchange is not None:
        adapted = []
        for indices, coefficients in zip(basis.exchange.source_indices, basis.exchange.coefficients, strict=True):
            combined = {}
            for index, coefficient in zip(indices, coefficients, strict=True):
                if coefficient == 0:
                    continue
                for key, amplitude in amplitudes[index].items():
                    value = coefficient * amplitude
                    combined[key] = combined[key] + value if key in combined else value
            adapted.append(combined)
        amplitudes = adapted
    return grid_shape, amplitudes
