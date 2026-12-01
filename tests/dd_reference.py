"""Independent Cartesian point-DD integration using explicit spin-product matrices."""

from functools import cache

import numpy as np

from pyticc.basis.angle import clebsch_gordan_half, gauss_legendre_dvr
from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature, build_channel_amplitudes
from pyticc.spin import DD_ELE_NUC_COEFF


@cache
def spin_matrices(two_s):
    m = np.arange(-two_s, two_s + 1, 2) / 2
    raising = np.zeros((len(m), len(m)), complex)
    for col, value in enumerate(m[:-1]):
        raising[col + 1, col] = np.sqrt((two_s / 2) * (two_s / 2 + 1) - value * (value + 1))
    return np.stack(((raising + raising.T) / 2, (raising - raising.T) / (2j), np.diag(m)))


@cache
def nuclear_element(spins, two_Ip, mip, two_I, mi, site):
    a, b = spins

    def state(angular, projection):
        return np.asarray(
            [clebsch_gordan_half(a, m1, b, m2, angular) if m1 + m2 == projection else 0.0 for m1 in range(-a, a + 1, 2) for m2 in range(-b, b + 1, 2)]
        )

    bra, ket = state(two_Ip, mip), state(two_I, mi)
    matrices = spin_matrices(a if site == 0 else b)
    return np.asarray([bra @ (np.kron(matrix, np.eye(b + 1)) if site == 0 else np.kron(np.eye(a + 1), matrix)) @ ket for matrix in matrices])


def direct_matrix(basis, interaction, R, indices, ntheta=12, nphi=24):
    x, w = gauss_legendre_dvr(-1, 1, ntheta)
    phi, wp = gauss_legendre_dvr(0, 2 * np.pi, nphi)
    theta = np.arccos(x)
    quadrature = AngularQuadrature(theta_X=theta, theta_weights_X=w, theta_Y=theta, theta_weights_Y=w, phi=phi, phi_weights=wp)
    shape, amplitudes = build_channel_amplitudes(basis, quadrature)
    rX, rY, tx, ty, ph = np.meshgrid(basis.monomer_X.vib.grids, basis.monomer_Y.vib.grids, theta, theta, phi, indexing="ij")
    rr = (rX, rY)
    angles = ((tx, ph), (ty, np.zeros_like(ph)))
    axes = tuple(np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)), axis=-1) for t, p in angles)
    monomers = (basis.monomer_X, basis.monomer_Y)
    models = (interaction.monomer_X, interaction.monomer_Y)
    cache_kernel = {}

    def kernel(bra, ket):
        key = (bra, ket)
        if key in cache_kernel:
            return cache_kernel[key]
        result = np.zeros(shape, complex)
        for source, target, sgn in ((0, 1, 1), (1, 0, -1)):
            e = 2 * source
            other = 2 * target
            nucsource = 4 + 2 * source
            nuctarget = 4 + 2 * target
            if bra[nucsource : nucsource + 2] != ket[nucsource : nucsource + 2] or bra[other : other + 2] != ket[other : other + 2]:
                continue
            if bra[e] != ket[e]:
                continue
            S = monomers[source].two_S
            row, col = (bra[e + 1] + S) // 2, (ket[e + 1] + S) // 2
            model = models[source]
            local = -model.ele_g_spin * spin_matrices(S)[:, row, col].copy()
            if row == col:
                local[2] -= model.ele_g_orb * ket[e] / 2
            t, p = angles[source]
            c, s = np.cos(t), np.sin(t)
            cp, sp = np.cos(p), np.sin(p)
            M = np.stack(
                (
                    cp * c * local[0] - sp * local[1] + cp * s * local[2],
                    sp * c * local[0] + cp * local[1] + sp * s * local[2],
                    -s * local[0] + c * local[2],
                ),
                axis=-1,
            )
            two_Ip, mip = bra[nuctarget : nuctarget + 2]
            two_I, mi = ket[nuctarget : nuctarget + 2]
            for site, (g, fraction) in enumerate(zip(models[target].nuc_g, models[target].site_fractions, strict=True)):
                nuc = nuclear_element(monomers[target].nuclear.two_spins, two_Ip, mip, two_I, mi, site)
                vector = (rr[target] * fraction)[..., None] * axes[target]
                vector[..., 2] += sgn * R
                length = np.linalg.norm(vector, axis=-1)
                unit = vector / length[..., None]
                result += (
                    g
                    * (np.einsum("...i,i->...", M, nuc) - 3 * np.einsum("...i,...i->...", M, unit) * np.einsum("...i,i->...", unit, nuc))
                    / length**3
                )
        result = result.reshape(-1) * DD_ELE_NUC_COEFF * interaction.scale
        cache_kernel[key] = result
        return result

    result = np.zeros((len(indices), len(indices)), complex)
    for i, bra in enumerate(indices):
        for j, ket in enumerate(indices):
            if basis[bra].two_K != basis[ket].two_K:
                continue
            for a, A in amplitudes[bra].items():
                for b, B in amplitudes[ket].items():
                    result[i, j] += np.sum(A.conj() * kernel(a, b) * B) / (2 * np.pi)
    return result
