"""Rovibronic reduced tensors and the complete effective hyperfine matrix."""

from collections.abc import Callable
from functools import cache
from math import sqrt
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from pyticc.fine_structure.basis import FSState
from pyticc.fine_structure.channel import FSMonomerBasis
from pyticc.hyperfine_structure.basis import HFSCoupledState, NuclearSpinSpec
from pyticc.hyperfine_structure.constants import HFSConstants
from pyticc.hyperfine_structure.tensors import (
    _w3,
    nuclear_pair_reduced_element,
    nuclear_reduced_element,
    scalar_coupling_element,
)

RovibronicTensor = Literal["orbital", "spin", "spin_dipole", "spin_dipole_offdiag", "rotation", "axis", "quadrupole_offdiag"]


@cache
def rovibronic_reduced_element(bra: FSState, ket: FSState, operator: RovibronicTensor) -> float:
    r"""
    Return one signed Hund-case-(a) rovibronic reduced tensor element.

    Formula:
        For a local electronic tensor A^k_p and normalized rotor functions
        sqrt[(2j+1)/(8*pi^2)] D^(j)*_(m,Omega)(alpha,beta,gamma),
        with Euler measure d(alpha) sin(beta)d(beta)d(gamma) on
        [0,2pi] x [0,pi] x [0,2pi] and orthonormal electronic spinors,

        <j' alpha'||A^k||j alpha>
          = (-1)^(j'-Omega') sqrt[(2j'+1)(2j+1)]
            (j' k j; -Omega' p Omega) <alpha'|A^k_p(mol)|alpha>,
        p=Omega'-Omega.

        alpha in the reduced-state label denotes (Lambda,S,Sigma,Omega),
        not the Euler angle; Omega=Lambda+Sigma. The local component index
        p is an integer in [-k,k]. Space-fixed components q obey
        <j'm'|A^k_q|jm>=(-1)^(j'-m') (j' k j;-m' q m)<j'||A^k||j>.

        'orbital' has k=1, A_0=Lambda; 'spin' has A_p=S_p;
        'spin_dipole' has A_0=2S_0 and A_+/-1=-S_+/-1.
        'spin_dipole_offdiag' has A_0=0, A_p=E^2_(2p) S_(-p), p=+/-1;
        E^2_(2p) changes Lambda by 2p and has unit orbital matrix element.
        'rotation' is N=j-S, with j's reduced element
        sqrt[j(j+1)(2j+1)] delta_(alpha'alpha) delta_(j'j).
        'axis' is C^2(n), with local component A_0=1.
        'quadrupole_offdiag' has k=2 and local elements 1 for
        p=+/-2, Lambda'=Lambda+p, Sigma'=Sigma.
        All unspecified local elements are zero, and v is diagonal.

    Inputs:
        bra, ket: FSState - signed rovibronic primitives
        operator: RovibronicTensor - one of the tensors defined above

    Returns:
        reduced: float - real dimensionless Wigner--Eckart element
    """
    if operator not in (
        "orbital",
        "spin",
        "spin_dipole",
        "spin_dipole_offdiag",
        "rotation",
        "axis",
        "quadrupole_offdiag",
    ):
        raise ValueError(f"Unknown rovibronic hyperfine tensor {operator!r}")
    if bra.v != ket.v or bra.two_S != ket.two_S:
        return 0.0
    if operator == "rotation":
        j = ket.two_j / 2.0
        generator = sqrt(j * (j + 1) * (ket.two_j + 1)) if bra == ket else 0.0
        return generator - rovibronic_reduced_element(bra, ket, "spin")
    rank = 2 if operator in ("axis", "quadrupole_offdiag") else 1
    two_p = bra.two_omega - ket.two_omega
    if two_p % 2 or abs(two_p) > 2 * rank:
        return 0.0
    p, local = two_p // 2, 0.0
    same_electronic = bra.two_lambda == ket.two_lambda and bra.two_sigma == ket.two_sigma
    if operator in ("axis", "orbital") and same_electronic and p == 0:
        local = 1.0 if operator == "axis" else ket.two_lambda / 2.0
    elif operator == "quadrupole_offdiag":
        if abs(p) == 2 and bra.two_sigma == ket.two_sigma and bra.two_lambda == ket.two_lambda + 2 * p:
            local = 1.0
    elif operator == "spin_dipole_offdiag":
        if abs(p) == 1 and bra.two_lambda == ket.two_lambda + 4 * p and bra.two_sigma == ket.two_sigma - 2 * p:
            S, sigma = ket.two_S / 2.0, ket.two_sigma / 2.0
            local = p * sqrt(max(0.0, S * (S + 1) - sigma * (sigma - p))) / sqrt(2)
    elif operator in ("spin", "spin_dipole") and bra.two_lambda == ket.two_lambda:
        S, sigma = ket.two_S / 2.0, ket.two_sigma / 2.0
        if bra.two_sigma == ket.two_sigma + 2 * p:
            if p == 0:
                local = sigma
            else:
                local = -p * sqrt(max(0.0, S * (S + 1) - sigma * (sigma + p))) / sqrt(2)
            if operator == "spin_dipole":
                local *= 2.0 if p == 0 else -1.0
    return (
        (-1.0) ** ((bra.two_j - bra.two_omega) // 2)
        * sqrt((bra.two_j + 1) * (ket.two_j + 1))
        * _w3(bra.two_j, 2 * rank, ket.two_j, -bra.two_omega, two_p, ket.two_omega)
        * local
    )


def _fs_reduced_cache(
    monomer: FSMonomerBasis,
) -> Callable[[HFSCoupledState, HFSCoupledState, RovibronicTensor], float]:
    @cache
    def element(bra: HFSCoupledState, ket: HFSCoupledState, operator: RovibronicTensor) -> float:
        left, right = monomer.blocks[bra.block], monomer.blocks[ket.block]
        c_left = left.transform @ left.coefficients[:, bra.tau_fs]
        c_right = right.transform @ right.coefficients[:, ket.tau_fs]
        return sum(
            a * b * rovibronic_reduced_element(row, column, operator)
            for row, a in zip(left.primitive_states, c_left, strict=True)
            for column, b in zip(right.primitive_states, c_right, strict=True)
            if a != 0.0 and b != 0.0
        )

    return element


def effective_hyperfine_hamiltonian(
    monomer: FSMonomerBasis,
    nuclear: NuclearSpinSpec,
    states: tuple[HFSCoupledState, ...],
    two_f: int,
    constants: HFSConstants,
) -> NDArray[np.float64]:
    r"""
    Build the hyperfine contribution in an existing-FS-eigenlevel basis.

    Formula:
        For each scalar A^k dot T^k, with fixed f and epsilon,

        H_(b'b) = (-1)^(j+I'+f) {I' j' f; j I k}
                    <b'||A^k||b><I'||T^k||I>.

        The individual terms and their coefficients are defined fully in
        HFSConstants. The nuclear-pair dipole term uses -sqrt(6) C^2(n)
        dot [I_1 x I_2]^2. The pair scalar is
        [I(I+1)-s_1(s_1+1)-s_2(s_2+1)]/2, diagonal in the FS level and I.
        Original fine-structure energies are not included in this matrix.

    Inputs:
        monomer: FSMonomerBasis - existing fine-structure eigenstates
        nuclear: NuclearSpinSpec - fixed two isotope spins
        states: tuple[HFSCoupledState,...] - one fixed-(v,f,epsilon) basis
        two_f: int - twice the conserved monomer f
        constants: HFSConstants - effective energy coefficients in Hartree

    Returns:
        matrix: NDArray[np.float64] - hyperfine energies, shape (n,n), with
            rows/columns following states; no hidden symmetrization
    """
    if not states:
        return np.zeros((0, 0), dtype=np.float64)
    if two_f < 0 or any(s.block < 0 or s.block >= len(monomer.blocks) for s in states):
        raise ValueError("Invalid f or fine-structure block index")
    block_keys = {(monomer.blocks[s.block].v, monomer.blocks[s.block].parity) for s in states}
    if len(block_keys) != 1 or len(set(states)) != len(states):
        raise ValueError("Hyperfine states require one fixed (v,epsilon) block and no duplicate levels")
    for state in states:
        block = monomer.blocks[state.block]
        if state.two_I not in nuclear.two_I_values or not 0 <= state.tau_fs < len(block.energies):
            raise ValueError("Invalid nuclear spin or fine-structure level index")
        if not abs(block.two_j - state.two_I) <= two_f <= block.two_j + state.two_I or (block.two_j + state.two_I - two_f) % 2:
            raise ValueError("Hyperfine state violates j+I->f triangle or half-integer rules")
        if not nuclear.allows(state.two_I, block.parity):
            raise ValueError("Hyperfine state violates the supplied nuclear exchange selection")
    if nuclear.exchange_parity is not None:
        for name in (
            "orbital",
            "fermi",
            "spin_dipole",
            "spin_dipole_offdiag",
            "spin_rotation",
            "quadrupole",
            "quadrupole_offdiag",
        ):
            if getattr(constants, name)[0] != getattr(constants, name)[1]:
                raise ValueError(f"Identical-nucleus exchange selection requires equal {name} site constants")
    reduced = _fs_reduced_cache(monomer)
    matrix = np.zeros((len(states), len(states)), dtype=np.float64)
    terms: tuple[tuple[str, RovibronicTensor, int], ...] = (
        ("orbital", "orbital", 1),
        ("fermi", "spin", 1),
        ("spin_dipole", "spin_dipole", 1),
        ("spin_dipole_offdiag", "spin_dipole_offdiag", 1),
        ("spin_rotation", "rotation", 1),
        ("quadrupole", "axis", 2),
        ("quadrupole_offdiag", "quadrupole_offdiag", 2),
    )
    for row, bra in enumerate(states):
        jp = monomer.blocks[bra.block].two_j
        for column, ket in enumerate(states):
            j = monomer.blocks[ket.block].two_j
            angular = {k: scalar_coupling_element(jp, bra.two_I, j, ket.two_I, two_f, k) for k in (1, 2)}
            for name, operator, rank in terms:
                for site, constant in enumerate(getattr(constants, name), 1):
                    if constant:
                        matrix[row, column] += (
                            constant
                            * angular[rank]
                            * reduced(bra, ket, operator)
                            * nuclear_reduced_element(nuclear, bra.two_I, ket.two_I, nucleus=site, rank=rank)
                        )
            if constants.spin_spin_dipole:
                matrix[row, column] -= (
                    sqrt(6)
                    * constants.spin_spin_dipole
                    * angular[2]
                    * reduced(bra, ket, "axis")
                    * nuclear_pair_reduced_element(nuclear, bra.two_I, ket.two_I)
                )
            if constants.spin_spin_scalar and bra == ket:
                nuclear_I, s1, s2 = (
                    bra.two_I / 2.0,
                    nuclear.two_spins[0] / 2.0,
                    nuclear.two_spins[1] / 2.0,
                )
                matrix[row, column] += constants.spin_spin_scalar * (nuclear_I * (nuclear_I + 1) - s1 * (s1 + 1) - s2 * (s2 + 1)) / 2
    return matrix
