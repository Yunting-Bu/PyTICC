"""Analytic field-free BF channel matrices of intermolecular ele/nuc DD."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from pyticc._typing import JaxDevice
from pyticc.basis.angle import clebsch_gordan_half
from pyticc.hyperfine_structure.diatom_diatom import HFSDiatomDiatomBasis
from pyticc.magnetic import DD_ELE_NUC_COEFF, EleNucDD
from pyticc.matrix.centrifugal import _hfs_channel_indices
from pyticc.matrix.interaction.dd_ele_nuc_angular import MonomerFactors


@dataclass(frozen=True)
class EleNucDDBasis:
    r"""Reusable analytic DD channel matrix with all angular integrals completed.

    Formula:
        V_cd(R)=sum_(n=0)^N A[n,c,d]/R^(n+3).
        A are the finite-basis CLOSED angular matrix elements of the exact
        displaced point-dipole operator. N is fixed by the retained rotor
        states; there is no user multipole/angular expansion cutoff.
        Both monomer directions and all nuclear sites are included.

    Members:
        basis: HFSDiatomDiatomBasis - physical fixed-(J,P) channel order
        coefficients: real array - A[n,bra,ket], Hartree bohr^(n+3)
        max_offset: float - largest active nuclear displacement in bohr;
            the closed expressions require every R>max_offset
    """

    basis: HFSDiatomDiatomBasis
    coefficients: NDArray[np.float64]
    max_offset: float

    def evaluate(self, R: float | NDArray[np.float64], channel_indices: Sequence[int] | None = None) -> NDArray[np.float64]:
        r"""Return the analytic DD matrix for a scalar or radial batch.

        Formula:
            V_cd(R)=sum_(n=0)^N A[n,c,d] R^(-n-3).
            A are the complete orthonormal fixed-(J,P) channel matrix
            coefficients prepared above. R is in bohr; V is in Hartree.

        Inputs:
            R: float or array - finite positive bohr distances, scalar or 1D
            channel_indices: sequence or None - unique nonnegative selected positions
        Returns:
            matrix: array - (n_selected,n_selected) or (n_R,n_selected,n_selected),
                bra row/ket column in supplied order; no angular quadrature
        """
        indices = _hfs_channel_indices(self.basis, channel_indices)
        radial = np.asarray(R, dtype=float)
        if radial.ndim > 1 or not np.all(np.isfinite(radial)) or np.any(radial <= self.max_offset):
            raise ValueError(f"dd_ele_nuc requires scalar/1D finite R>{self.max_offset} bohr on all retained vibrational nodes")
        powers = radial[..., None] ** (-np.arange(3, 3 + len(self.coefficients), dtype=float))
        coeff = self.coefficients[:, indices][:, :, indices]
        return np.einsum("...n,nij->...ij", powers, coeff, optimize=True)

    def evaluate_device(self, R: NDArray[np.float64], device: JaxDevice, channel_indices: Sequence[int] | None = None) -> jax.Array:
        r"""Evaluate the same closed DD matrix on a JAX CPU/GPU device.

        Formula:
            V_cd(R)=sum_(n=0)^N A[n,c,d] R^(-n-3), with the same
            complete normalized channel coefficients as evaluate().
            R is in bohr and V in Hartree.

        Inputs:
            R: array - 1D finite bohr distances outside the site's orientation spheres
            device: JaxDevice - selected propagation device
            channel_indices: sequence or None - unique nonnegative selected positions
        Returns:
            matrix: jax.Array - (n_R,n_selected,n_selected), Hartree
        """
        indices = _hfs_channel_indices(self.basis, channel_indices)
        radial = np.asarray(R, dtype=float)
        if radial.ndim != 1 or not np.all(np.isfinite(radial)) or np.any(radial <= self.max_offset):
            raise ValueError("dd_ele_nuc device evaluation requires a finite radial batch outside all target site spheres")
        rr = jax.device_put(radial, device)
        coefficients = jax.device_put(self.coefficients[:, indices][:, :, indices], device)
        return jnp.einsum("rn,nij->rij", rr[:, None] ** (-jnp.arange(3, 3 + len(coefficients), dtype=float)), coefficients)


def prepare(basis: HFSDiatomDiatomBasis, interaction: EleNucDD) -> EleNucDDBasis:
    r"""Prepare the COMPLETE ele/nuc DD operator in the HFS eigenchannel basis.

    Formula:
        V=-sqrt(6) alpha^2/(4m_p) sum_(X->Y,Y->X) sum_(a,p,q)
          g_a (-1)^(p+q) <1p,1q|2,p+q> M_source,p I_target,a,q
          C_(2,-p-q)(s_a)/s_a^3,
        M=m_ele/mu_B=-(g_orb L+g_spin S).
        Uncouple f_X+f_Y->f12 using CG coefficients, insert the source
        Wigner--Eckart magnetic matrix and the analytic target rotor/nuclear
        integrals, and recouple to the channel order. All nuclear projections
        are finite internal sums, never additional propagated channels.
        Both signed K contributions are combined with the existing normalized
        parity expansion once. For complete-molecule exchange V_eta=T.T V T;
        invariance under the source exchange involution is checked first.
        Output coefficients retain the complete finite angular integral for
        R>|d_a|; no point-tensor angular expansion/truncation is performed.

    Inputs:
        basis: HFSDiatomDiatomBasis - normalized fixed-(J,P) channels
        interaction: EleNucDD - two matching isotope/magnetic models
    Returns:
        prepared: EleNucDDBasis - real closed channel matrix, ready for CPU/JAX
    """
    _hfs_channel_indices(basis, None)
    if not isinstance(interaction, EleNucDD):
        raise TypeError("Expected EleNucDD")
    monomers = (basis.monomer_X, basis.monomer_Y)
    magnetic = (interaction.monomer_X, interaction.monomer_Y)
    for monomer, model in zip(monomers, magnetic, strict=True):
        if monomer.nuclear.exchange_parity is not None and (model.masses[0] != model.masses[1] or model.nuc_g[0] != model.nuc_g[1]):
            raise ValueError("Equivalent nuclei require identical site masses and nuclear g factors")
    if basis.exchange is not None and magnetic[0] != magnetic[1]:
        raise ValueError("Complete-molecule exchange requires identical DDMonomer inputs for X,Y")
    source_basis = basis if basis.exchange is None else replace(basis, channels=basis.exchange.source_channels, exchange=None)
    matrices = []
    max_offset = 0.0
    for source_index, target_index, direction in ((0, 1, 1), (1, 0, -1)):
        source_model, target_model = magnetic[source_index], magnetic[target_index]
        fs = monomers[source_index].fine_structure
        if interaction.scale == 0.0 or (source_model.ele_g_spin * fs.two_S == 0.0 and source_model.ele_g_orb * fs.two_lambda_abs == 0.0):
            continue
        if not any(g * s for g, s in zip(target_model.nuc_g, monomers[target_index].nuclear.two_spins, strict=True)):
            continue
        target_grid = np.asarray(monomers[target_index].vib.grids)
        if not np.all(np.isfinite(target_grid)) or np.any(target_grid <= 0):
            raise ValueError("dd_ele_nuc requires finite positive target bond-length nodes in bohr")
        offset = max(abs(f) * float(np.max(target_grid)) for f in target_model.site_fractions)
        max_offset = max(max_offset, offset)
        source = MonomerFactors(monomers[source_index], source_model)
        target = MonomerFactors(monomers[target_index], target_model, direction)
        for row, bra in enumerate(source_basis):
            for column in range(row + 1):
                ket = source_basis[column]
                if bra.two_K != ket.two_K:
                    continue
                bra_labels = ((bra.block_X, bra.tau_X), (bra.block_Y, bra.tau_Y))
                ket_labels = ((ket.block_X, ket.tau_X), (ket.block_Y, ket.tau_Y))
                sp, sk = bra_labels[source_index], ket_labels[source_index]
                tp, tk = bra_labels[target_index], ket_labels[target_index]
                reduced = source.ele_reduced(*sp, *sk)
                if reduced == 0.0:
                    continue
                fxp, fyp = monomers[0].blocks[bra.block_X].two_f, monomers[1].blocks[bra.block_Y].two_f
                fx, fy = monomers[0].blocks[ket.block_X].two_f, monomers[1].blocks[ket.block_Y].two_f
                coeff = []
                for K, weight_bra in source_basis.signed_K_components(row):
                    weight_ket = dict(source_basis.signed_K_components(column))[K]
                    for mx in range(-fx, fx + 1, 2):
                        my = K - mx
                        if abs(my) > fy:
                            continue
                        initial = clebsch_gordan_half(fx, mx, fy, my, ket.two_f12)
                        if initial == 0.0:
                            continue
                        for p in (-1, 0, 1):
                            mxp = mx + (2 * p if source_index == 0 else -2 * p)
                            myp = K - mxp
                            if abs(mxp) > fxp or abs(myp) > fyp:
                                continue
                            final = clebsch_gordan_half(fxp, mxp, fyp, myp, bra.two_f12)
                            if final == 0.0:
                                continue
                            ms, msp = (mx, mxp) if source_index == 0 else (my, myp)
                            mt, mtp = (my, myp) if source_index == 0 else (mx, mxp)
                            moment = source.ele(*sp, msp, *sk, ms, p)
                            if moment == 0.0:
                                continue
                            field = target.target(*tp, mtp, *tk, mt, p)
                            if len(coeff) < len(field):
                                coeff.extend([0.0] * (len(field) - len(coeff)))
                            factor = weight_bra * weight_ket * initial * final * moment
                            for n, value in enumerate(field):
                                coeff[n] += factor * value
                while len(matrices) < len(coeff):
                    matrices.append(np.zeros((len(source_basis), len(source_basis))))
                for n, value in enumerate(coeff):
                    matrices[n][row, column] += value
                    if row != column:
                        matrices[n][column, row] += value
    if not matrices:
        matrices = [np.zeros((len(source_basis), len(source_basis)))]
    coefficients = np.asarray(matrices) * DD_ELE_NUC_COEFF * interaction.scale
    if basis.exchange is not None:
        exchange = basis.exchange
        perm = exchange.permutation
        transformed = coefficients[:, perm[:, None], perm] * exchange.phases[:, None] * exchange.phases
        if not np.allclose(
            coefficients,
            transformed,
            atol=128 * np.finfo(float).eps * max(float(np.max(abs(coefficients), initial=0)), np.finfo(float).tiny),
            rtol=2e-12,
        ):
            raise ValueError("dd_ele_nuc violates complete-molecule exchange symmetry")
        T = np.zeros((len(source_basis), len(basis)))
        for col, (positions, weights) in enumerate(zip(exchange.source_indices, exchange.coefficients, strict=True)):
            np.add.at(T[:, col], positions, weights)
        coefficients = np.einsum("ai,nab,bj->nij", T, coefficients, T, optimize=True)
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("dd_ele_nuc preparation produced nonfinite coefficients")
    coefficients.setflags(write=False)
    return EleNucDDBasis(basis, coefficients, max_offset)
