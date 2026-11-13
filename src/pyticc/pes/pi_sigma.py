"""Rigid-monomer 2Pi+1Sigma B/F expansion files, including NO-H2 and OH-H2."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import interp1d

from pyticc.basis.angle import clebsch_gordan_half, norm_reduced_wigner_d_half
from pyticc.constants import EnergyUnit, energy_to_au
from pyticc.pes.spin_resolved_diatom_diatom import SpinResolvedDiatomDiatomPES, orbital_product_states


def _read_expansion(path: Path) -> tuple[NDArray[np.float64], tuple[tuple[int, int, int, bool], ...], NDArray[np.float64]]:
    """Read a numeric B/F expansion without executing the supplier's Python code."""
    tokens = iter(path.read_text(encoding="utf-8").split())
    try:
        n_R = int(next(tokens))
        if n_R < 4:
            raise ValueError("B/F expansion needs at least four radial knots for cubic interpolation")
        radii = np.asarray([float(next(tokens)) for _ in range(n_R)])
        n_terms = int(next(tokens))
        if n_terms < 1:
            raise ValueError("B/F expansion must contain at least one angular term")
        terms, coefficients = [], []
        for _ in range(n_terms):
            l_X, l_Y, ell = (int(next(tokens)) for _ in range(3))
            flag = next(tokens).upper()
            if flag not in ("T", "F"):
                raise ValueError("B/F expansion diagonal flag must be T or F")
            diagonal = flag == "T"
            if min(l_X, l_Y, ell) < 0 or not abs(l_X - l_Y) <= ell <= l_X + l_Y:
                raise ValueError("Invalid B/F expansion angular ranks")
            if (diagonal and (l_X + l_Y + ell) % 2) or (not diagonal and l_X < 2):
                raise ValueError("B/F term is incompatible with Hermitian Pi-state orbital matrices")
            terms.append((l_X, l_Y, ell, diagonal))
            coefficients.append([float(next(tokens)) for _ in range(n_R)])
    except StopIteration as error:
        raise ValueError("Truncated B/F expansion file") from error
    if next(tokens, None) is not None:
        raise ValueError("Unexpected trailing data in B/F expansion file")
    values = np.asarray(coefficients, dtype=np.float64)
    if not np.all(np.isfinite(radii)) or np.any(radii <= 0) or np.any(np.diff(radii) <= 0) or not np.all(np.isfinite(values)):
        raise ValueError("B/F expansion must be finite with strictly increasing positive radial knots")
    if len(set(terms)) != len(terms):
        raise ValueError("B/F expansion angular terms must be unique")
    return radii, tuple(terms), values


def _angular_term(
    l_X: int,
    l_Y: int,
    ell: int,
    kappa: int,
    theta_X: NDArray[np.float64],
    theta_Y: NDArray[np.float64],
    phi: NDArray[np.float64],
) -> NDArray[np.complex128]:
    r"""Return one coupled B/F angular function in the existing PyTICC FS gauge.

    Formula:
        A^kappa_(l_X,l_Y,l)=sum_m <l_X m,l_Y -m|l 0>
          d^(l_X)_(m,kappa)(theta_X) d^(l_Y)_(-m,0)(theta_Y) exp(i m phi),
        |m|<=min(l_X,l_Y), kappa=0 for B and kappa=2 for F.
        Raw Wigner d functions are obtained by removing sqrt[(2l+1)/2]
        from the existing normalized functions. Equivalently, in the frame
        where X lies in xz and Y has azimuth phi_Y=-phi, the Y function is
        Racah normalized C_(l_Y,-m)(theta_Y,phi_Y). X:(phi,theta_X,0) and
        Y:(0,theta_Y,0) match the existing FS/HFS contraction kernel.
        A^0_000=1; A^0_(l,0,l)=P_l(cos(theta_X));
        A^2_(2,0,2)=sqrt(3/8) sin(theta_X)^2.
        These are CG-coupled B/F functions, not bare 3j expansion functions.

    Inputs:
        l_X,l_Y,ell: int - nonnegative integral expansion ranks
        kappa: int - orbital tensor projection 0 or 2, distinct from channel K
        theta_X,theta_Y,phi: arrays - same-shaped angular coordinates, radians

    Returns:
        values: complex array - dimensionless angular function in node order
    """
    value = np.zeros(theta_X.shape, dtype=np.complex128)
    for m in range(-min(l_X, l_Y), min(l_X, l_Y) + 1):
        coefficient = clebsch_gordan_half(2 * l_X, 2 * m, 2 * l_Y, -2 * m, 2 * ell)
        if coefficient == 0:
            continue
        d_X = np.asarray(norm_reduced_wigner_d_half(2 * l_X, 2 * m, 2 * kappa, theta_X)) / np.sqrt((2 * l_X + 1) / 2)
        d_Y = np.asarray(norm_reduced_wigner_d_half(2 * l_Y, -2 * m, 0, theta_Y)) / np.sqrt((2 * l_Y + 1) / 2)
        value += coefficient * d_X * d_Y * np.exp(1j * m * phi)
    return value


def load_pi_sigma_pes(data_file: str | Path, *, coefficient_unit: EnergyUnit = "cm-1") -> SpinResolvedDiatomDiatomPES:
    r"""Load a rigid 2Pi+1Sigma B/F file as a complete two-orbital PES callback.

    The angular expansion follows Klos et al., JCP 146, 114301 (2017),
    doi:10.1063/1.4977992, Eqs. (1), (6), and (7). Orbital indices below
    explicitly use bra row and ket column with kappa=Lambda_bra-Lambda_ket.

    Formula:
        B(R,q)=sum_t B_t(R) A^0_t(q), F(R,q)=sum_t F_t(R) A^2_t(q),
        W(R,q)=[[B,F*],[F,B]] in orbital order (Lambda_X,Lambda_Y)=(-1,0),(+1,0).
        B_t and F_t use the CG-coupled angular functions defined in
        _angular_term; the F element W_(+,-) has Lambda_bra-Lambda_ket=+2.
        Odd l_X+l_Y+l F terms are allowed and generally make F complex.
        Hermitian conjugation supplies W_(-,+), including their correct sign.
        R coefficients are cubic-interpolated with scipy interp1d, kind=cubic,
        as in the supplier's pot_noh2.py. Extrapolation is rejected.

        The operator is spin independent: S_X=1/2, S_Y=0, S=1/2, and the
        returned spin surface axis has length one. The callback receives
        (r_X,r_Y,theta_X,theta_Y,phi), but the supplied expansion has fixed
        monomer bond lengths and does not depend on r_X,r_Y. Reusing it over
        a vibrational grid cannot add missing bond-length dependence.
        R and bonds are in bohr, angles in radians, output in Hartree.
        For the NO-H2 files, theta_X=0 means the N end points toward H2;
        the intermolecular vector points from NO to H2. No atom-axis reversal
        is performed automatically. The file's fixed vibrational-average bond
        lengths are r_NO=2.180284 bohr and r_H2=1.448736 bohr.

    Inputs:
        data_file: str | Path - supplier's numeric B/F expansion file:
            n_R, radial knots, n_terms, then (l_X,l_Y,l,T/F) and n_R coefficients
        coefficient_unit: energy unit - units of stored coefficients, default cm-1

    Returns:
        pes: SpinResolvedDiatomDiatomPES - full two-orbital scalar-R and
            batched-R callbacks with spin axis (two_S=1,); no DD or FC terms
    """
    radii, terms, coefficients = _read_expansion(Path(data_file))
    interpolation = interp1d(radii, coefficients * energy_to_au(1.0, coefficient_unit), kind="cubic", axis=-1, bounds_error=True)

    def evaluate_many(R: NDArray[np.float64], coordinates: NDArray[np.float64]) -> NDArray[np.complex128]:
        points = np.asarray(R, dtype=np.float64)
        geometry = np.asarray(coordinates, dtype=np.float64)
        if points.ndim != 1 or not np.all(np.isfinite(points)):
            raise ValueError("Pi+Sigma PES radial batch must be a finite one-dimensional array")
        if geometry.ndim != 2 or geometry.shape[0] != 5 or not np.all(np.isfinite(geometry)):
            raise ValueError("Pi+Sigma PES coordinates must be finite with shape (5,n_grid)")
        radial = np.asarray(interpolation(points))
        diagonal = np.zeros((points.size, geometry.shape[1]), dtype=np.float64)
        off_diagonal = np.zeros_like(diagonal, dtype=np.complex128)
        for index, (l_X, l_Y, ell, is_diagonal) in enumerate(terms):
            angular = _angular_term(l_X, l_Y, ell, 0 if is_diagonal else 2, geometry[2], geometry[3], geometry[4])
            if is_diagonal:
                diagonal += radial[index, :, None] * angular.real
            else:
                off_diagonal += radial[index, :, None] * angular
        result = np.empty((points.size, geometry.shape[1], 1, 2, 2), dtype=np.complex128)
        result[..., 0, 0, 0] = result[..., 0, 1, 1] = diagonal
        result[..., 0, 1, 0] = off_diagonal
        result[..., 0, 0, 1] = off_diagonal.conj()
        return result

    def evaluate(R: float, coordinates: NDArray[np.float64]) -> NDArray[np.complex128]:
        return evaluate_many(np.asarray([R]), coordinates)[0]

    return SpinResolvedDiatomDiatomPES(evaluate, (1,), orbital_product_states(2, 0), interaction_many=evaluate_many)
