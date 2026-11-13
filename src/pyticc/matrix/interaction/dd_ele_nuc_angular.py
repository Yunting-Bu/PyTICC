"""Analytic monomer factors for the complete ele/nuc dipole channel matrix."""

from dataclasses import dataclass
from functools import cache
from math import sqrt

import numpy as np

from pyticc.basis.angle import clebsch_gordan_half
from pyticc.hyperfine_structure.monomer import HFSMonomerBasis
from pyticc.hyperfine_structure.operators import rovibronic_reduced_element
from pyticc.hyperfine_structure.tensors import _w3, _w6, nuclear_reduced_element
from pyticc.magnetic import DDMonomer
from pyticc.matrix.interaction.dd_geometry import point_tensor_coefficients


@dataclass(eq=False)
class MonomerFactors:
    """Per-preparation caches of analytic electronic and nuclear-site tensors.

    Members:
        monomer: HFSMonomerBasis - physical signed primitive eigenvectors
        magnetic: DDMonomer - moments and internal site mass fractions
        direction: int - +1 for source X/target Y, -1 for source Y/target X;
            C^2(-s)=C^2(s) maps both to s=R zhat+direction*d*n
    """

    monomer: HFSMonomerBasis
    magnetic: DDMonomer
    direction: int = 1

    def __post_init__(self) -> None:
        self.ele_reduced = cache(self._ele_reduced)
        self.target = cache(self._target)
        self._effective_nuc = cache(self._effective_nuc)
        self._radial = cache(self._radial)
        self._primitive = cache(self._primitive)

    def _ele_reduced(self, bp: int, tp: int, b: int, t: int) -> float:
        r"""Return <a'f'||m_ele/mu_B||af> with the nuclear spin a spectator.

        Formula:
            R=sum_(u',u) C[u',a']C[u,a] delta_(I'I)
             (-1)^(j'+I+f+1) sqrt[(2f'+1)(2f+1)]
             {j' f' I;f j 1}[-g_orb <u'||L||u>-g_spin <u'||S||u>].
            u=(v,j,Omega,Lambda,S,Sigma,I) labels signed primitives; C are
            complete HFS eigenvectors, including monomer parity once.
            This is Wigner--Eckart normalization <f'm'|M_p|fm>=
            (-1)^(f'-m')(f' 1 f;-m' p m)<f'||M||f>.
            All angular momenta are dimensionless in hbar units.

        Inputs:
            bp,tp,b,t: int - bra and ket (block,tau) monomer eigenlevels

        Returns:
            reduced: float - dimensionless moment in Bohr magnetons
        """
        left, right = self.monomer.blocks[bp], self.monomer.blocks[b]
        if left.v != right.v or abs(left.two_f - right.two_f) > 2:
            return 0.0
        result = 0.0
        for up, cp in zip(left.primitive_states, left.primitive_coefficients[:, tp], strict=True):
            if cp == 0.0:
                continue
            for u, c in zip(right.primitive_states, right.primitive_coefficients[:, t], strict=True):
                if c == 0.0 or up.two_I != u.two_I:
                    continue
                jp, j = up.fs_state.two_j, u.fs_state.two_j
                factor = (
                    (-1.0) ** ((jp + u.two_I + right.two_f) // 2 + 1)
                    * sqrt((left.two_f + 1) * (right.two_f + 1))
                    * _w6(jp, left.two_f, u.two_I, right.two_f, j, 2)
                )
                if factor == 0.0:
                    continue
                moment = -self.magnetic.ele_g_orb * rovibronic_reduced_element(up.fs_state, u.fs_state, "orbital")
                moment -= self.magnetic.ele_g_spin * rovibronic_reduced_element(up.fs_state, u.fs_state, "spin")
                result += cp * c * factor * moment
        return result

    def ele(self, bp: int, tp: int, mp: int, b: int, t: int, m: int, p: int) -> float:
        r"""Return a spherical electronic moment in the monomer eigenbasis.

        Formula:
            <tau',f',m'|M_p|tau,f,m>=
            (-1)^(f'-m')(f' 1 f;-m' p m)<tau',f'||M||tau,f>.
            M=m_ele/mu_B=-(g_orb L+g_spin S); angular momenta use hbar
            units and monomer eigenvectors are orthonormal. f,m here are
            physical quantum numbers; integer arguments store 2f,2m.

        Inputs:
            bp,tp,mp,b,t,m: int - bra/ket block,tau and doubled BF projection
            p: int - electronic vector component -1,0,1
        Returns:
            element: float - dimensionless electronic moment in Bohr magnetons
        """
        if mp - m != 2 * p:
            return 0.0
        fp, f = self.monomer.blocks[bp].two_f, self.monomer.blocks[b].two_f
        return (-1.0) ** ((fp - mp) // 2) * _w3(fp, 2, f, -mp, 2 * p, m) * self.ele_reduced(bp, tp, b, t)

    def _effective_nuc(self, two_Ip: int, two_I: int, n: int) -> float:
        r"""Combine both physical sites BEFORE projection to preserve exact selection zeros.

        Formula:
            N_n(I',I)=sum_(a=1,2) g_a (direction*fraction_a)^n
                       <I'||I_a||I>.
            For identical spin-half nuclei, I=0<->1 has N_even=0 exactly;
            this follows from opposite site reduced elements, not zeroing a
            resulting potential matrix. Nuclear moments use nuclear magnetons.
        """
        return sum(
            g * (self.direction * fraction) ** n * nuclear_reduced_element(self.monomer.nuclear, two_Ip, two_I, nucleus=site)
            for site, (g, fraction) in enumerate(zip(self.magnetic.nuc_g, self.magnetic.site_fractions, strict=True), 1)
        )

    def _radial(self, vp: int, v: int, n: int) -> float:
        r"""Return sum_g chi_v'(g) r_g^n chi_v(g), in bohr^n, using discrete PODVR normalization."""
        vib = self.monomer.vib
        return float(np.dot(vib.wavefunctions[:, vp] * vib.grids**n, vib.wavefunctions[:, v]))

    def _primitive(self, jp: int, two_Ip: int, fp: int, mp: int, j: int, two_I: int, f: int, m: int, omega: int, p: int) -> tuple[float, ...]:
        r"""Return exact rotor/nuclear coefficients before vibrational averaging.

        Formula:
            B_n=sum_(q,mi) [-sqrt(6)(-1)^(p+q)<1p,1q|2,p+q>]
             <j'mj',I'mi'|f'm'><jmj,Imi|fm>
             (-1)^(I'-mi')(I' 1 I;-mi' q mi) N_n(I',I)
             a_n(j'mj',jmj,Omega,t=-p-q).
            mi'=mi+q, mj=m-mi, mj'=m'-mi'. All projection arguments to
            CG/3j and this function are doubled integers, except p,q,t.
            a_n are COMPLETE coefficients of the closed angular integral,
            not a truncated expansion of the point tensor. B_n is dimensionless.
        """
        result = []
        for q in (-1, 0, 1):
            geom = -p - q
            tensor = -sqrt(6) * (-1.0) ** (p + q) * clebsch_gordan_half(2, 2 * p, 2, 2 * q, 4)
            if tensor == 0.0:
                continue
            for mi in range(-two_I, two_I + 1, 2):
                mip = mi + 2 * q
                mj = m - mi
                mjp = mp - mip
                if abs(mip) > two_Ip or abs(mj) > j or abs(mjp) > jp:
                    continue
                nuclear = (-1.0) ** ((two_Ip - mip) // 2) * _w3(two_Ip, 2, two_I, -mip, 2 * q, mi)
                factor = tensor * nuclear * clebsch_gordan_half(jp, mjp, two_Ip, mip, fp) * clebsch_gordan_half(j, mj, two_I, mi, f)
                if factor == 0.0:
                    continue
                geometry = point_tensor_coefficients(jp, mjp, j, mj, omega, geom)
                if len(result) < len(geometry):
                    result.extend([0.0] * (len(geometry) - len(result)))
                for n, coefficient in enumerate(geometry):
                    if coefficient != 0.0:
                        result[n] += factor * coefficient * self._effective_nuc(two_Ip, two_I, n)
        return tuple(result) if result else (0.0,)

    def _target(self, bp: int, tp: int, mp: int, b: int, t: int, m: int, p: int) -> tuple[float, ...]:
        r"""Return coefficients B_n for the target geometry/nuclear operator.

        Formula:
            B(R)=sum_n B_n/R^(n+3),
            B_n=sum_(u',u) C[u',a'] C[u,a] delta_(Lambda',Lambda)
             delta_(Sigma',Sigma) delta_(S',S) <v'|r^n|v> B_n(u',u).
            m'=m-p. Site displacements, nuclear g factors, CG/3j factors
            and complete geometric angular integration are inside B_n(u',u).
            All primitive coefficients, including arbitrarily small nonzero
            ones, are retained. The coefficients have units bohr^n.
        """
        if mp - m != -2 * p:
            return (0.0,)
        left, right = self.monomer.blocks[bp], self.monomer.blocks[b]
        result = []
        for up, cp in zip(left.primitive_states, left.primitive_coefficients[:, tp], strict=True):
            if cp == 0.0:
                continue
            sp = up.fs_state
            for u, c in zip(right.primitive_states, right.primitive_coefficients[:, t], strict=True):
                s = u.fs_state
                if c == 0.0 or (sp.two_lambda, sp.two_sigma, sp.two_S) != (s.two_lambda, s.two_sigma, s.two_S):
                    continue
                coeff = self._primitive(sp.two_j, up.two_I, left.two_f, mp, s.two_j, u.two_I, right.two_f, m, s.two_omega, p)
                if len(result) < len(coeff):
                    result.extend([0.0] * (len(coeff) - len(result)))
                for n, value in enumerate(coeff):
                    if value != 0.0:
                        result[n] += cp * c * value * self._radial(sp.v, s.v, n)
        return tuple(result) if result else (0.0,)
