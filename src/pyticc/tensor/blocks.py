"""Matrix elements of irreducible tensor products on normalized PyTICC bases."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from math import sqrt
from typing import TYPE_CHECKING, Self, cast

if TYPE_CHECKING:
    from pyticc.matrix.interaction.spin_amplitudes import AngularQuadrature
    from pyticc.matrix.interaction.spin_kernels import SpinVBasis

import numpy as np
from numpy.typing import NDArray

from pyticc.basis.angle import clebsch_gordan_half
from pyticc.spin.atom import AtomFSBasis, AtomicTensor, atomic_reduced_element
from pyticc.spin.channel import ExchangeAdaptation, SpinChannelBasis
from pyticc.spin.diatom import DiatomFSBasis, FSState, RovibronicTensor, build_primitive_states, rovibronic_reduced_element
from pyticc.spin.monomer import Monomer, SpinCoupledState
from pyticc.spin.nuclear import NuclearSpinSpec, nuclear_reduced_element, scalar_coupling_element, w6

from .algebra import Word
from .registry import NUCLEAR, channel_id, pair_rank

Matrix = NDArray[np.float64]


@dataclass(frozen=True)
class Evaluator:
    """Tensor matrix evaluator on one normalized basis.

    Members:
        basis: supported basis identifier.
        evaluate: component word or scalar product kernel returning [bra,ket].
        partners: signed-state inversion permutation for Hund case (a).
    """

    basis: str
    evaluate: Callable[..., Matrix]
    partners: tuple[int, ...] = ()
    exchange: ExchangeAdaptation | None = None

    def __call__(self, *args: object) -> Matrix:
        return self.evaluate(*args)


def atomic_block(fs: AtomFSBasis) -> Evaluator:
    r"""Build atomic scalar products in the fixed LS term.

    Formula:
        l.S=[j(j+1)-l(l+1)-S(S+1)]/2 and j=l+S, in units of hbar.
        Each scalar is diagonal in normalized |(l S) j m> states.

    Inputs:
        fs: atomic fine structure levels.

    Returns:
        Evaluator yielding dimensionless [j',j] matrices in input level order.
    """

    def scalar(a: str, b: str) -> Matrix:
        j = np.array(fs.two_j_levels) / 2
        lval, spin = fs.two_L / 2, fs.two_S / 2
        squares = {"total_j": j * (j + 1), "spin": spin * (spin + 1), "orbital": lval * (lval + 1)}
        cross = (squares["total_j"] - squares["spin"] - squares["orbital"]) / 2
        if a == b:
            return np.diag(np.broadcast_to(squares[a], j.shape))
        return np.diag(cross + (squares[a] if b == "total_j" else 0))

    return Evaluator("atom_fs", scalar)


def signed_block(states: tuple[FSState, ...]) -> Evaluator:
    r"""Build a signed Hund-case-(a) component evaluator.

    Formula:
        V_0=m, V_q=-q sqrt[(x-dqm)(x+dqm+1)/2], m'=m+dq for q=+/-1.
        (x,m,d)=(j,Omega,-1) or (S,Sigma,+1). l_0=Lambda, l_{+/-1}=0.
        E_d sends Lambda to Lambda+d. Each word acts from right to left.
        The final normalized bra must match all three signed projections.

    Inputs:
        states: fixed (v,j,S,|Lambda|) block, angular momenta in hbar.

    Returns:
        Callable returning a dimensionless (n_state,n_state) matrix [bra,ket].
    """
    positions = {s: i for i, s in enumerate(states)}
    if not states or len(positions) != len(states) or any(s.partner not in positions for s in states):
        raise ValueError("Expected unique signed states with inversion partners")
    if len({(s.v, s.two_j, s.two_S, abs(s.two_lambda)) for s in states}) != 1:
        raise ValueError("Expected one fixed (v,j,S,|Lambda|) block")

    first = states[0]
    if len(states) != len(build_primitive_states((first.v,), (first.two_j,), abs(first.two_lambda), first.two_S)):
        raise ValueError("Expected a complete signed Hund case (a) block")

    @cache
    def word(components: Word) -> Matrix:
        result = np.zeros((len(states), len(states)))
        for col, ket in enumerate(states):
            omega, sigma, lam = ket.two_omega, ket.two_sigma, ket.two_lambda
            value = 1.0
            for name, q in reversed(components):
                if name == "E":
                    lam += 2 * q
                elif name == "l":
                    value *= lam / 2 if q == 0 else 0.0
                else:
                    if name == "j":
                        x, m, d = ket.two_j / 2, omega / 2, -1
                        omega -= 2 * q
                    else:
                        x, m, d = ket.two_S / 2, sigma / 2, 1
                        sigma += 2 * q
                    value *= m if q == 0 else -q * sqrt((x - d * q * m) * (x + d * q * m + 1) / 2)
                if not value:
                    break
            if value and abs(lam) == abs(ket.two_lambda):
                bra = FSState(ket.v, ket.two_j, omega, lam, ket.two_S, sigma)
                if bra in positions:
                    result[positions[bra], col] = value
        return result

    return Evaluator("hund_a", word, tuple(positions[s.partner] for s in states))


@dataclass(frozen=True)
class EigenBasis:
    r"""Diatomic fine-structure eigenbasis in the signed primitive representation.

    Formula:
        C=U_parity U_FS, |tau> = sum_a C[a,tau] |a>.
        The primitive states are orthonormal and C is real.

    Members:
        states: signed Hund case (a) basis in PyTICC order.
        coefficients: eigenvectors [primitive, tau].
    """

    states: tuple[FSState, ...]
    coefficients: Matrix

    @classmethod
    def from_block(cls, fs: DiatomFSBasis, index: int) -> Self:
        """Combine parity adaptation and diagonalization for one (v,j,parity) block."""
        block = fs.blocks[index]
        return cls(block.primitive_states, block.transform @ block.coefficients)


def _reduced_evaluator(fs: AtomFSBasis | DiatomFSBasis):
    """Cache reduced matrix elements and eigenvectors for the lifetime of one evaluator."""

    @cache
    def eigen(index: int) -> EigenBasis:
        assert isinstance(fs, DiatomFSBasis)
        return EigenBasis.from_block(fs, index)

    @cache
    def reduced(bra: SpinCoupledState, ket: SpinCoupledState, name: str) -> float:
        if isinstance(fs, AtomFSBasis):
            return atomic_reduced_element(fs.two_L, fs.two_S, fs.two_j_levels[bra.fs_block], fs.two_j_levels[ket.fs_block], cast(AtomicTensor, name))
        left, right = eigen(bra.fs_block), eigen(ket.fs_block)
        return sum(
            x * y * rovibronic_reduced_element(u, v, cast(RovibronicTensor, name))
            for u, x in zip(left.states, left.coefficients[:, bra.tau_fs], strict=True)
            if x
            for v, y in zip(right.states, right.coefficients[:, ket.tau_fs], strict=True)
            if y
        )

    return reduced


def hyperfine_block(fs: AtomFSBasis | DiatomFSBasis, nuclear: NuclearSpinSpec, states: tuple[SpinCoupledState, ...], two_f: int) -> Evaluator:
    r"""Recouple a rovibronic or atomic tensor with a nuclear tensor.

    Formula:
        H_{a'b',ab}=(-1)^(a+b'+f) {b' a' f; a b k} <a'||A^k||a><b'||B^k||b>.
        a=j, b=I, k=1,2. All coupled states are normalized, hbar=1.

    Inputs:
        fs, nuclear: underlying FS basis and isotope spins.
        states, two_f: ordered coupled levels at fixed twice-f and parity.

    Returns:
        Tensor contraction yielding dimensionless (n_state,n_state) [bra,ket].
    """

    reduced = _reduced_evaluator(fs)

    def j(s: SpinCoupledState) -> int:
        return fs.two_j_levels[s.fs_block] if isinstance(fs, AtomFSBasis) else fs.blocks[s.fs_block].two_j

    @cache
    def scalar(a: str, b: str) -> Matrix:
        rank = NUCLEAR[b]
        result = np.zeros((len(states), len(states)))
        for i, u in enumerate(states):
            for h, v in enumerate(states):
                factor = scalar_coupling_element(j(u), u.two_I, j(v), v.two_I, two_f, rank)
                if factor:
                    factor *= nuclear_reduced_element(nuclear, u.two_I, v.two_I, nucleus=int(b[1]), rank=rank)
                if factor:
                    result[i, h] = factor * reduced(u, v, a)
        return result

    return Evaluator("atom_hfs" if isinstance(fs, AtomFSBasis) else "diatom_hfs", scalar)


def _recouple(ap: int, bp: int, fp: int, a: int, b: int, f: int, k: int, second: bool) -> float:
    r"""Lift a one-body reduced element to a coupled pair with doubled quantum numbers except k.

    Formula:
        For normalized |(ab)f>, W=sqrt((2f'+1)(2f+1)).
        A: delta(b',b)(-1)^(a'+b+f+k) W {a' f' b; f a k}.
        B: delta(a',a)(-1)^(a+b+f'+k) W {b' f' a; f b k}.
    """
    if (ap != a if second else bp != b) or abs(fp - f) > 2 * k:
        return 0.0
    phase = a + b + fp if second else ap + b + f
    six = w6(bp, fp, a, f, b, 2 * k) if second else w6(ap, fp, b, f, a, 2 * k)
    return (-1.0) ** (phase // 2 + k) * sqrt((fp + 1) * (f + 1)) * six


def _channel_elements(mon: Monomer):
    """Recouple a monomer operator into normalized eigenstates of its (v,f,parity) block."""
    fs, nuclear = mon.fs, mon.nuclear
    element = _reduced_evaluator(fs)

    def j(state: SpinCoupledState) -> int:
        return fs.two_j_levels[state.fs_block] if isinstance(fs, AtomFSBasis) else fs.blocks[state.fs_block].two_j

    @cache
    def reduced(i: int, t: int, h: int, u: int, name: str, rank: int) -> float:
        left, right = mon.blocks[i], mon.blocks[h]
        fp, f = left.two_f, right.two_f
        if left.v != right.v or left.parity != right.parity or not abs(fp - f) <= 2 * rank <= fp + f:
            return 0.0
        if name == "total_f":
            return sqrt(f * (f + 2) * (f + 1) / 4) if (i, t) == (h, u) else 0.0
        site = name in NUCLEAR
        if site and nuclear is None:
            raise ValueError(f"Tensor {name} requires nuclear spin on the selected monomer")
        if nuclear is None:
            return element(left.coupled_states[t], right.coupled_states[u], name)
        result = 0.0
        for bra, x in zip(left.coupled_states, left.coefficients[:, t], strict=True):
            if not x:
                continue
            for ket, y in zip(right.coupled_states, right.coefficients[:, u], strict=True):
                if not y or (site and (bra.fs_block, bra.tau_fs) != (ket.fs_block, ket.tau_fs)):
                    continue
                factor = _recouple(j(bra), bra.two_I, fp, j(ket), ket.two_I, f, rank, site)
                if factor:
                    local = (
                        nuclear_reduced_element(nuclear, bra.two_I, ket.two_I, nucleus=int(name[1]), rank=rank) if site else element(bra, ket, name)
                    )
                    result += float(x * y) * factor * local
        return result

    return reduced


def _orbital_transform(basis: SpinChannelBasis, index: int) -> dict[int, float]:
    c = basis[index]
    eps = basis.monomer_X.blocks[c.block_X].parity * basis.monomer_Y.blocks[c.block_Y].parity
    return {
        ell: sqrt(2 * (2 * ell + 1) / ((1 + (c.two_K == 0)) * (basis.two_J + 1))) * clebsch_gordan_half(c.two_fXY, c.two_K, 2 * ell, 0, basis.two_J)
        for ell in range(abs(basis.two_J - c.two_fXY) // 2, (basis.two_J + c.two_fXY) // 2 + 1)
        if eps * (-1) ** ell == basis.system_parity
    }


def channel_block(basis: SpinChannelBasis, quadrature: "AngularQuadrature | None" = None, vbasis: "SpinVBasis | None" = None) -> Evaluator:
    r"""Evaluate field-free two-body scalar tensors in normalized spin channels.

    Formula:
        F=f_X+f_Y and J=F+L are coupled momenta, f=j without nuclear spin.
        X.Y gives delta_F delta_K D(f_X',f_Y';f_X,f_Y;F,k) X_red Y_red.
        L.A gives sum_L U'_L U_L D(F',L;F,L;J,1) sqrt[L(L+1)(2L+1)]
        times the reduced element of A recoupled to F. All momenta are in hbar.
        For identical monomers, apply the sparse exchange projection after assembly.

    Inputs:
        basis: ordered monomers with fixed total J and parity.
        quadrature, vbasis: optional angular grid and channel amplitudes for C(2,R).

    Returns:
        Evaluator of dimensionless angular matrices in bra,ket order.
    """
    X, Y = basis.monomer_X, basis.monomer_Y
    key = channel_id(X, Y)
    exchange = basis.exchange
    if exchange is not None:
        basis = replace(basis, channels=exchange.source_channels, exchange=None)
        vbasis = None
    red_x, red_y = _channel_elements(X), _channel_elements(Y)
    transform = cache(lambda i: _orbital_transform(basis, i))

    @cache
    def scalar(a: str, b: str) -> Matrix:
        if a == "C2":
            from pyticc.matrix.interaction.spin_kernels import dd_ele_ele_matrix

            if quadrature is None:
                raise ValueError("C(2,R) requires angular quadrature")
            if b == "dipole_pair":
                from pyticc.matrix.interaction.spin_kernels import contract_spin_vbasis, prepare_spin_vbasis

                scalar_basis = vbasis if vbasis is not None and vbasis.scalar else prepare_spin_vbasis(basis, quadrature)
                tx, ty, phi = np.meshgrid(quadrature.theta_X, quadrature.theta_Y, quadrature.phi, indexing="ij", sparse=True)
                angular = (2 * np.cos(tx) * np.cos(ty) - np.sin(tx) * np.sin(ty) * np.cos(phi)) / sqrt(6)
                return contract_spin_vbasis(scalar_basis, np.broadcast_to(angular, scalar_basis.grid_shape)).real
            return -dd_ele_ele_matrix(basis, quadrature, vbasis=vbasis) / sqrt(6)
        for name in (a, b):
            if name[2:] in NUCLEAR and not (X if name.startswith("X.") else Y).has_nuclear_spin:
                raise ValueError(f"{name} requires nuclear spin on the selected monomer")
        rank = pair_rank(key, b)
        second = b.startswith("Y.")
        result = np.zeros((len(basis), len(basis)))
        for i, p in enumerate(basis):
            xp, yp, fp = X.blocks[p.block_X].two_f, Y.blocks[p.block_Y].two_f, p.two_fXY
            for j, c in enumerate(basis):
                x, y, f = X.blocks[c.block_X].two_f, Y.blocks[c.block_Y].two_f, c.two_fXY
                if a == "L":
                    if second and (p.block_X, p.tau_X) != (c.block_X, c.tau_X):
                        continue
                    if not second and (p.block_Y, p.tau_Y) != (c.block_Y, c.tau_Y):
                        continue
                    angular = _recouple(xp, yp, fp, x, y, f, 1, second)
                    if angular:
                        angular *= sum(
                            w
                            * transform(j).get(ell, 0.0)
                            * scalar_coupling_element(fp, 2 * ell, f, 2 * ell, basis.two_J, 1)
                            * sqrt(ell * (ell + 1) * (2 * ell + 1))
                            for ell, w in transform(i).items()
                        )
                else:
                    if fp != f or p.two_K != c.two_K:
                        continue
                    angular = scalar_coupling_element(xp, yp, x, y, f, rank) * red_x(p.block_X, p.tau_X, c.block_X, c.tau_X, a[2:], rank)
                if angular:
                    local = (
                        red_y(p.block_Y, p.tau_Y, c.block_Y, c.tau_Y, b[2:], rank)
                        if second
                        else red_x(p.block_X, p.tau_X, c.block_X, c.tau_X, b[2:], rank)
                    )
                    result[i, j] = angular * local
        return result

    return Evaluator(key, scalar, exchange=exchange)
