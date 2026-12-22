# Tensor operator derivation for `AtomDiatom_FS`

Angular momenta are in units of $\hbar$. Each term has its own matrix numbering. Within a term, $M_i$ corresponds to `mi` in the generated kernel.

## Operator definitions

- `operator` = `xi(R)*dot(L,S_Y)`

## Term 1 · `operator` · `angular_0`

Basis `atom_diatom_fs`. Angular momenta are in units of $\hbar$. Rows label bra states and columns label ket states.

### 1. Input operator

$$
O=\mathrm{L}\cdot\mathrm{Y.spin}
$$

### 2. Expansion and selection rules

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

### 3. Matrix elements by term

$$
M_{0}=\delta_X(-1)^{f_X+f_Y+F'+1}\begin{Bmatrix}f_Y'&F'&f_X\\F&f_Y&1\end{Bmatrix}\sqrt{(2F'+1)(2F+1)}\mathrm{Y.spin}_{\rm red}\sum_L U'_{K'L} U_{KL}D_1(F',L;F,L;J)G(L)
$$

$$
M_{1}=M_{0}
$$

### 4. Matrix assembly

Set $O=M_{1}$. In each product $(AB)_{ij}=\sum_t A_{it} B_{tj}$, sum over every retained state in the block.

This term contributes $H_{1}=\xi(R)\,O$.

## Total matrix

$$
H=H_{1}
$$
