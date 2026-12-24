"""Analytic matrix elements in the phase conventions of pyticc.spin."""

from typing import cast

import sympy as sp

from .algebra import Factor, Word, _Group
from .registry import ATOM, DIATOM, PAIRS, pair_rank

_SIGNED = r"""
Use normalized signed states $|v,j,\Omega,\Lambda,S,\Sigma\rangle$ at fixed $v,j,S,|\Lambda|$.
Substitute $N=j-S$ and couple the spherical components in the Condon–Shortley convention.
The projector $\mathcal P$ restricts intermediate states to the retained block.
Adjacent components without $\mathcal P$ act before projection.

$$
T^k_q(A,B)=\sum_{p=-a}^{a}\langle ap,b(q-p)|kq\rangle A_pB_{q-p},
\qquad A^1\cdot B^1=-\sqrt3\,T^0_0(A,B).
$$

The two tensors have ranks $a$ and $b$. Each elementary vector has rank one.
Terms with $|q-p|>b$ vanish. The adjoints obey $V_q^\dagger=(-1)^q V_{-q}$ and $E_d^\dagger=E_{-d}$.

Apply the factors to the ket from right to left. The body-fixed components of $j$ reverse the usual ladder direction.
For $q=\pm1$, define $F(x,m,d)=\sqrt{(x-dm)(x+dm+1)/2}$ with $d=\pm1$.
The electronic shift $E_d$ changes $\Lambda$ by an integer $d$.

$$
\begin{aligned}
j_q|\Omega\rangle&=-qF(j,\Omega,-q)|\Omega-q\rangle,\\
S_q|\Sigma\rangle&=-qF(S,\Sigma,q)|\Sigma+q\rangle,\\
E_d|\Lambda\rangle&=|\Lambda+d\rangle .
\end{aligned}
$$

The components $j_0,S_0,l_0$ give $\Omega,\Sigma,\Lambda$, respectively.
The final state must satisfy $\Omega'=\Lambda'+\Sigma'$. Transitions outside the physical range vanish.
The following product of Kronecker deltas enforces the three projection selection rules.

$$
D(u,v,w)=\delta_{\Omega',\Omega+u}\delta_{\Sigma',\Sigma+v}\delta_{\Lambda',\Lambda+w}.
$$
"""

_COUPLED = r"""
In normalized coupled states $|(a b)c m\rangle$, a scalar product conserves $c$ and $m$.
Expand $A^k\cdot B^k=\sum_{q=-k}^k(-1)^q A^k_q B^k_{-q}$.
Apply the Wigner–Eckart theorem to each factor.

$$
\langle a'm'|A^k_q|am\rangle=(-1)^{a'-m'}
\begin{pmatrix}a'&k&a\\-m'&q&m\end{pmatrix}\langle a'\Vert A^k\Vert a\rangle .
$$

Sum over the magnetic projections with the bra and ket Clebsch–Gordan coefficients.
The resulting recoupling factor is

$$
D_k(a',b';a,b;c)=(-1)^{a+b'+c}
\begin{Bmatrix}b'&a'&c\\a&b&k\end{Bmatrix}.
$$

The matrix element is $D_k A_{\rm red} B_{\rm red}$.
The triangle conditions require $|a'-a|\le k\le a'+a$ and $|b'-b|\le k\le b'+b$.
Write $G(x)=\sqrt{x(x+1)(2x+1)}$ and $G_1=G$.
For rank two, $G_2(x)=G(x)\sqrt{(2x-1)(2x+3)/6}$ for $x\ge1$ and $G_2(x)=0$ otherwise.
"""

_ATOMIC = r"""
Couple the atomic angular momenta as $(l S)j$ and set $W=\sqrt{(2j'+1)(2j+1)}$.
The orbital and spin reduced matrix elements are, respectively,

$$
(-1)^{l+S+j+k}W
\begin{Bmatrix}l&j'&S\\ j&l&k\end{Bmatrix}G_k(l),\qquad
(-1)^{l+S+j'+1}W
\begin{Bmatrix}S&j'&l\\ j&S&1\end{Bmatrix}G(S).
$$

Use the first expression with $k=1$ for `orbital` and $k=2$ for `quadrupole`.
Use the second for `spin`. The reduced matrix element of `total_j` is $\delta_{j'j}G(j)$.
"""

_MOLECULAR = r"""
For the diatom, set $p=\Omega'-\Omega$ and hold $v,S$ fixed.
Let $C$ contain the fine-structure eigenvectors in the signed basis, including the parity transformation.
The reduced matrix in `EigenBasis` is $C'^\dagger R C$, where the signed matrix elements are

$$
R_{\alpha'\alpha}=(-1)^{j'-\Omega'}\sqrt{(2j'+1)(2j+1)}
\begin{pmatrix} j'&k&j\\-\Omega'&p&\Omega\end{pmatrix} t_p .
$$

Define $s_0=\Sigma$ and $s_{\pm1}=\mp\sqrt{[S(S+1)-\Sigma(\Sigma\pm1)]/2}$.
All unlisted local elements vanish.

- For `orbital` and `axis`, use $\Lambda$ and $1$, respectively, when $\Delta\Lambda=\Delta\Sigma=0$.
- For `spin`, use $s_p$ when $\Delta\Lambda=0$ and $\Delta\Sigma=p$. For `spin_dipole`, multiply by $3\delta_{p0}-1$.
- For `rotation`, the reduced element is $\delta_{\alpha'\alpha}G(j)-R_{\rm spin}$, with $j$ included in $\alpha$.
- For `quadrupole_offdiag`, use $1$ when $|p|=2$, $\Delta\Lambda=p$ and $\Delta\Sigma=0$.
- For `spin_dipole_offdiag`, use $s_{-p}$ when $|p|=1$, $\Delta\Lambda=2p$ and $\Delta\Sigma=-p$.
"""

_NUCLEAR = r"""
Use $|(j I)f\rangle$ at fixed $f$ and parity. The subscripts of $I$ and $Q$ identify the nucleus.
Their ranks are one and two, respectively. For a single nucleus the reduced element is $\delta_{I'I}G_k(I)$.
For two nuclear spins coupled as $(s_1s_2)I$, the reduced element at site 1 is

$$
(-1)^{s_1+s_2+I+k}\sqrt{(2I'+1)(2I+1)}
\begin{Bmatrix}s_1&I'&s_2\\I&s_1&k\end{Bmatrix} G_k(s_1).
$$

For site 2, interchange $s_1$ and $s_2$ and replace $I$ by $I'$ in the phase.
"""

_CHANNEL = r"""
For field-free channels, couple $f_X$ and $f_Y$ to $F$, then couple $F$ and $L$ to $J$.
The labels $X,Y$ specify the monomer order. Use $f=j$ on each side without nuclear spin. Fix $J$ and the total parity $P$.
Each monomer reduced element conserves its vibrational label and parity.
For relative orbital angular momentum, contract in the space-fixed frame and transform to
the parity-adapted body-fixed basis with

$$
U_{KL}=\sqrt{\frac{2(2L+1)}{(1+\delta_{K0})(2J+1)}}\langle FK,L0|JK\rangle
$$

Sum over $|J-F|\le L\le J+F$ subject to $\epsilon_X\epsilon_Y(-1)^L=P$.
Evaluate $U'$ with the bra labels $F',K'$. The factor $\delta_X$ or $\delta_Y$ fixes the complete spectator level.
Multiply the angular matrix by the supplied radial coefficient.
For identical partners in an exchange sector, check exchange invariance and project with the normalized exchange coefficients.
"""


_HFS_CHANNEL = r"""
For each monomer couple $(j I)f$ and set $W_f=\sqrt{(2f'+1)(2f+1)}$.
An electronic or rotational tensor preserves the nuclear state and contributes

$$
\delta_{I'I}(-1)^{j'+I+f+k}W_f
\begin{Bmatrix}j'&f'&I\\ f&j&k\end{Bmatrix}\langle j'\Vert A^k\Vert j\rangle .
$$

A nuclear tensor preserves the full fine-structure level $\alpha$ and contributes

$$
\delta_{\alpha'\alpha}(-1)^{j+I+f'+k}W_f
\begin{Bmatrix}I'&f'&j\\ f&I&k\end{Bmatrix}\langle I'\Vert B^k\Vert I\rangle .
$$

Transform both reduced matrices to the monomer eigenbasis with $C_{f'}^\dagger R C_f$.
The total generator of a monomer is diagonal in its levels with reduced element $G(f)$.
"""


def _shift(symbol: str, n: int) -> str:
    return symbol if n == 0 else f"({symbol}{n:+d})"


def _word(word: Word) -> str:
    delta = {"j": 0, "S": 0, "E": 0}
    factors = []
    sign = 1
    for name, q in reversed(word):
        if name == "E":
            delta[name] += q
        elif name == "l":
            factors.append(_shift(r"\Lambda", delta["E"]))
        else:
            m = _shift(r"\Omega" if name == "j" else r"\Sigma", delta[name])
            d = -q if name == "j" else q
            if q:
                sign *= -q
            factors.append(m if not q else rf"F({name},{m},{d})")
            delta[name] += d
    lhs = r"\,".join(rf"{a}_{{{q}}}" for a, q in word)
    rhs = ("-" if sign < 0 else "") + r"\,".join(reversed(factors))
    return rf"\langle a'|{lhs}|a\rangle={rhs}\,D({delta['j']},{delta['S']},{delta['E']})"


def _scalar(basis: str, a: str, b: str) -> str:
    left, right = [r"\mathrm{" + x.replace("_", r"\_") + "}" for x in (a, b)]
    if basis == "atom_fs":
        orb, s, j = r"l(l+1)", r"S(S+1)", r"j(j+1)"
        squares = {"orbital": orb, "spin": s, "total_j": j}
        cross = rf"\tfrac12[{j}-{orb}-{s}]"
        return r"\delta_{j'j}\left(" + (squares[a] if a == b else cross + ("+" + squares[a] if b == "total_j" else "")) + r"\right)"
    if a == "local":
        return r"\delta_{K'K}\sum_{\alpha,g} A_{i\alpha g}^*\,\xi(R,r_g,\theta_g)\,A_{j\alpha g}" + (
            r"\Lambda_\alpha\Sigma_\alpha" if b == "lambda_sigma" else ""
        )
    if a == "C2" and b == "dipole_pair":
        return r"\langle i|(2\cos\theta_X\cos\theta_Y-\sin\theta_X\sin\theta_Y\cos\phi)/\sqrt6|j\rangle_{\rm BF}"
    if a == "C2":
        return r"\langle i|(3 S_{Xz} S_{Yz}-\boldsymbol S_X\cdot\boldsymbol S_Y)/\sqrt6|j\rangle_{\rm BF}"
    if basis not in PAIRS:
        k = (ATOM if basis == "atom_hfs" else DIATOM)[a]
        angular = rf"D_{k}(j',I';j,I;f)"
    elif a != "L":
        k = pair_rank(basis, a)
        angular = rf"\delta_{{F'F}}\delta_{{K'K}}D_{k}(f_X',f_Y';f_X,f_Y;F)"
    else:
        recoupling = (
            r"\delta_Y(-1)^{f_X'+f_Y+F+1}\begin{Bmatrix}f_X'&F'&f_Y\\F&f_X&1\end{Bmatrix}"
            if b.startswith("X.")
            else r"\delta_X(-1)^{f_X+f_Y+F'+1}\begin{Bmatrix}f_Y'&F'&f_X\\F&f_Y&1\end{Bmatrix}"
        )
        return recoupling + r"\sqrt{(2F'+1)(2F+1)}" + right + r"_{\rm red}\sum_L U'_{K'L} U_{KL}D_1(F',L;F,L;J)G(L)"
    return angular + left + r"_{\rm red}" + right + r"_{\rm red}"


def render(basis: str, tex: str, nodes: list[Factor], indices: dict[Factor, int]) -> str:
    """Render exact factors, intermediate products and basis transformations.

    Inputs:
        basis, tex: selected PyTICC representation and input expression.
        nodes, indices: ordered contraction graph and matrix labels.

    Returns:
        Markdown derivation with LaTeX formulae.
    """
    lines = [
        "# Tensor matrix elements",
        f"Basis `{basis}`. Angular momenta are in units of $\\hbar$. Rows label bra states and columns label ket states.",
        "## 1. Input operator",
        f"$$\nO={tex}\n$$",
        "## 2. Expansion and selection rules",
    ]
    scalars = {n[0] for n in nodes if isinstance(n, tuple) and isinstance(n[0], str)}
    if basis == "atom_fs":
        lines.append(
            r"At fixed $l,S$, expand the square of $\boldsymbol j=\boldsymbol l+\boldsymbol S$ "
            r"and evaluate the result in normalized states $|(lS)jm\rangle$."
        )
    elif "local" in scalars:
        lines.append(
            r"In the molecular frame, $l_0=\Lambda$ and $S_0=\Sigma$. "
            r"The channel amplitudes $A$ include quadrature weights. The index $g$ runs over the PODVR and angular grid, "
            r"and $\alpha$ labels electronic components. The function $\xi$ supplies the energy at each grid point."
        )
    elif "C2" in scalars:
        lines.append(
            r"Choose $z\parallel R$ in the body-fixed frame, so $C^2_q(\hat R)=\delta_{q0}$. "
            r"Project the rank-two product of the two unit axes or electron spins onto the normalized channels."
        )
    elif basis == "hund_a":
        lines.append(_SIGNED)
    if basis in ("atom_hfs", "diatom_hfs") or (basis in PAIRS and scalars - {"C2", "local"}):
        lines.append(_COUPLED)
        if basis == "atom_hfs" or "atom" in PAIRS.get(basis, ()):
            lines.append(_ATOMIC)
        if basis == "diatom_hfs" or "diatom" in PAIRS.get(basis, ()):
            lines.append(_MOLECULAR)
        if basis in PAIRS and basis.endswith("_hfs"):
            lines.extend([_NUCLEAR, _HFS_CHANNEL])
        lines.append(_CHANNEL if basis in PAIRS else _NUCLEAR)
    lines.append("## 3. Matrix elements by term")
    for i, node in enumerate(nodes):
        if isinstance(node, _Group):
            terms = []
            for product, weight in node.terms:
                if weight:
                    chain = r"\,".join(f"M_{{{indices[f]}}}" for f in product)
                    terms.append(("-" if weight < 0 else "+") + ("" if abs(weight) == 1 else sp.latex(abs(weight))) + chain)
            rhs = "".join(terms).lstrip("+")
        elif isinstance(node[0], str):
            rhs = _scalar(basis, *cast(tuple[str, str], node))
        else:
            rhs = _word(cast(Word, node))
        lines.append(f"$$\nM_{{{i}}}={rhs}\n$$")
    lines.extend(
        [
            "## 4. Matrix assembly",
            rf"Set $O=M_{{{len(nodes) - 1}}}$. In each product $(AB)_{{ij}}=\sum_t A_{{it}} B_{{tj}}$, "
            "sum over every retained state in the block.",
        ]
    )
    if basis == "hund_a":
        lines.append(
            r"Project onto parity $\epsilon$ with $O^\epsilon=U_\epsilon^\dagger O U_\epsilon$. "
            r"Construct the columns of $U_\epsilon$ by normalizing the nonzero combinations "
            r"$|a\rangle+\epsilon\eta(-1)^{j-S}|\bar a\rangle$ for each inversion pair. "
            r"For a $\Sigma$ state, $\eta$ is the reflection parity. Otherwise $\eta=1$."
        )

    return "\n\n".join(line.strip() for line in lines) + "\n"
