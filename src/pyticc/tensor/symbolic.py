"""Symbolic angular factors in the same conventions as the numeric block evaluators."""

from typing import cast

import sympy as sp

from .algebra import Expression, Factor, Word, _Group
from .registry import ATOM, DIATOM, PAIRS, pair_rank


def _factor(node: Factor, basis: str) -> sp.Expr:
    if isinstance(node, _Group):
        # Matrix products imply sums over independent intermediate indices.
        return sp.Function("Matrix", commutative=False)(_sum(node.terms, basis))
    j, s, omega, sigma, lam = sp.symbols("j S Omega Sigma Lambda")
    if isinstance(node[0], str):
        a, b = cast(tuple[str, str], node)
        if a == "local":
            return sp.Function("Project")(lam * sigma if b == "lambda_sigma" else sp.S.One)
        if a == "C2":
            return sp.Symbol("M_electric" if b == "dipole_pair" else "M_dd") / (-sp.sqrt(6))
        if basis == "atom_fs":
            orb = sp.Symbol("l")
            square = {"orbital": orb * (orb + 1), "spin": s * (s + 1), "total_j": j * (j + 1)}
            val = square[a] if a == b else (square["total_j"] - square["orbital"] - square["spin"]) / 2 + (square[a] if b == "total_j" else 0)
            return val * sp.KroneckerDelta(j, sp.Symbol("j_prime"))
        red = sp.Function("Reduced")
        w6 = sp.Function("Wigner6j")
        if basis in PAIRS:
            x, xp, y, yp, f, fp, k, kp = sp.symbols("j_X j_X_prime j_Y j_Y_prime F F_prime K K_prime")
            if basis.endswith("_hfs"):
                x, xp, y, yp = sp.symbols("f_X f_X_prime f_Y f_Y_prime")
            if a == "L":
                ell, J = sp.symbols("L J")
                radial = (
                    sp.Function("U")(fp, kp, ell)
                    * sp.Function("U")(f, k, ell)
                    * (-1) ** (f + ell + J)
                    * w6(ell, fp, J, f, ell, 1)
                    * sp.sqrt(ell * (ell + 1) * (2 * ell + 1))
                )
                if b.startswith("X."):
                    return (
                        sp.Symbol("delta_Y")
                        * (-1) ** (xp + y + f + 1)
                        * sp.sqrt((2 * fp + 1) * (2 * f + 1))
                        * w6(xp, fp, y, f, x, 1)
                        * red(sp.Symbol(b), xp, x)
                        * sp.Function("SumAllowedL")(radial)
                    )
                return (
                    sp.Symbol("delta_X")
                    * (-1) ** (x + y + fp + 1)
                    * sp.sqrt((2 * fp + 1) * (2 * f + 1))
                    * w6(yp, fp, x, f, y, 1)
                    * red(sp.Symbol(b), yp, y)
                    * sp.Function("SumAllowedL")(radial)
                )
            prefactor = sp.KroneckerDelta(f, fp) * sp.KroneckerDelta(k, kp)
            rank = pair_rank(basis, a)
        else:
            x, xp, y, yp, f = sp.symbols("j j_prime I I_prime f")
            rank = (ATOM if basis == "atom_hfs" else DIATOM)[a]
            prefactor = sp.S.One
        return prefactor * (-1) ** (x + yp + f) * w6(yp, xp, f, x, y, rank) * red(sp.Symbol(a), xp, x) * red(sp.Symbol(b), yp, y)
    value = sp.S.One
    for name, q in reversed(cast(Word, node)):
        if name == "E":
            lam += q
        elif name == "l":
            value *= lam
        else:
            x, m, d = (j, omega, -q) if name == "j" else (s, sigma, q)
            value *= m if q == 0 else -q * sp.sqrt((x - d * m) * (x + d * m + 1) / 2)
            if name == "j":
                omega += d
            else:
                sigma += d
    return (
        value
        * sp.KroneckerDelta(sp.Symbol("Omega_prime"), omega)
        * sp.KroneckerDelta(sp.Symbol("Sigma_prime"), sigma)
        * sp.KroneckerDelta(sp.Symbol("Lambda_prime"), lam)
    )


def _sum(terms: tuple, basis: str) -> sp.Expr:
    return sp.Add(*(weight * sp.Mul(*(_factor(n, basis) for n in product)) for product, weight in terms if weight))


def symbolic(expression: Expression, basis: str) -> sp.Expr:
    r"""Represent an angular kernel as a SymPy expression.

    Formula:
        O=sum_t c_t product_i M_ti, ordered Matrix factors denote intermediate
        sums in the retained block. Reduced tensors and allowed L sums are formal.
        Ladder amplitudes and recoupling follow signed_block and channel_block.

    Inputs:
        expression: linear combination of dimensionless angular factors.
        basis: internal normalized block type.

    Returns:
        Symbolic matrix element in bra/ket order, hbar=1.
    """
    return _sum(tuple(expression.terms.items()), basis)
