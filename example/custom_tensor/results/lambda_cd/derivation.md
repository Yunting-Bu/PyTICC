# Tensor operator derivation for `HundCaseA`

Angular momenta are in units of $\hbar$. Each term has its own matrix numbering. Within a term, $M_i$ corresponds to `mi` in the generated kernel.

## Operator definitions

- `p_distortion` = `-p_D/2 * anti(N**2, hc(E(-2)*T(2,N,S)[+2]))`

- `q_distortion` = `q_D/2 * anti(N**2, hc(E(-2)*T(2,N,N)[+2]))`

## Term 1 · `p_distortion` · `angular_0`

Basis `hund_a`. Angular momenta are in units of $\hbar$. Rows label bra states and columns label ket states.

### 1. Input operator

$$
O=- \frac{1}{2}\,(\mathrm{N}\cdot\mathrm{N}\,\mathcal P\,(E_{-2}\,[N\otimes S]^{2}_{2}+(E_{-2}\,[N\otimes S]^{2}_{2})^\dagger)+(E_{-2}\,[N\otimes S]^{2}_{2}+(E_{-2}\,[N\otimes S]^{2}_{2})^\dagger)\,\mathcal P\,\mathrm{N}\cdot\mathrm{N})
$$

### 2. Expansion and selection rules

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

### 3. Matrix elements by term

$$
M_{0}=\langle a'|j_{-1}\,j_{1}|a\rangle=-F(j,(\Omega-1),1)\,F(j,\Omega,-1)\,D(0,0,0)
$$

$$
M_{1}=\langle a'|j_{-1}\,S_{1}|a\rangle=-F(j,\Omega,1)\,F(S,\Sigma,1)\,D(1,1,0)
$$

$$
M_{2}=\langle a'|S_{-1}\,j_{1}|a\rangle=-F(S,\Sigma,-1)\,F(j,\Omega,-1)\,D(-1,-1,0)
$$

$$
M_{3}=\langle a'|S_{-1}\,S_{1}|a\rangle=-F(S,(\Sigma+1),-1)\,F(S,\Sigma,1)\,D(0,0,0)
$$

$$
M_{4}=\langle a'|j_{0}\,j_{0}|a\rangle=\Omega\,\Omega\,D(0,0,0)
$$

$$
M_{5}=\langle a'|j_{0}\,S_{0}|a\rangle=\Omega\,\Sigma\,D(0,0,0)
$$

$$
M_{6}=\langle a'|S_{0}\,j_{0}|a\rangle=\Sigma\,\Omega\,D(0,0,0)
$$

$$
M_{7}=\langle a'|S_{0}\,S_{0}|a\rangle=\Sigma\,\Sigma\,D(0,0,0)
$$

$$
M_{8}=\langle a'|j_{1}\,j_{-1}|a\rangle=-F(j,(\Omega+1),-1)\,F(j,\Omega,1)\,D(0,0,0)
$$

$$
M_{9}=\langle a'|j_{1}\,S_{-1}|a\rangle=-F(j,\Omega,-1)\,F(S,\Sigma,-1)\,D(-1,-1,0)
$$

$$
M_{10}=\langle a'|S_{1}\,j_{-1}|a\rangle=-F(S,\Sigma,1)\,F(j,\Omega,1)\,D(1,1,0)
$$

$$
M_{11}=\langle a'|S_{1}\,S_{-1}|a\rangle=-F(S,(\Sigma-1),1)\,F(S,\Sigma,-1)\,D(0,0,0)
$$

$$
M_{12}=-M_{0}+M_{1}+M_{2}-M_{3}+M_{4}-M_{5}-M_{6}+M_{7}-M_{8}+M_{9}+M_{10}-M_{11}
$$

$$
M_{13}=\langle a'|E_{-2}\,j_{1}\,S_{1}|a\rangle=F(j,\Omega,-1)\,F(S,\Sigma,1)\,D(-1,1,-2)
$$

$$
M_{14}=\langle a'|E_{-2}\,S_{1}\,S_{1}|a\rangle=F(S,(\Sigma+1),1)\,F(S,\Sigma,1)\,D(0,2,-2)
$$

$$
M_{15}=\langle a'|S_{-1}\,j_{-1}\,E_{2}|a\rangle=F(S,\Sigma,-1)\,F(j,\Omega,1)\,D(1,-1,2)
$$

$$
M_{16}=\langle a'|S_{-1}\,S_{-1}\,E_{2}|a\rangle=F(S,(\Sigma-1),-1)\,F(S,\Sigma,-1)\,D(0,-2,2)
$$

$$
M_{17}=M_{13}-M_{14}+M_{15}-M_{16}
$$

$$
M_{18}=-\frac{1}{2}M_{12}\,M_{17}-\frac{1}{2}M_{17}\,M_{12}
$$

### 4. Matrix assembly

Set $O=M_{18}$. In each product $(AB)_{ij}=\sum_t A_{it} B_{tj}$, sum over every retained state in the block.

Project onto parity $\epsilon$ with $O^\epsilon=U_\epsilon^\dagger O U_\epsilon$. Construct the columns of $U_\epsilon$ by normalizing the nonzero combinations $|a\rangle+\epsilon\eta(-1)^{j-S}|\bar a\rangle$ for each inversion pair. For a $\Sigma$ state, $\eta$ is the reflection parity. Otherwise $\eta=1$.

This term contributes $H_{1}=p_{D}\,O$.

## Term 2 · `q_distortion` · `angular_1`

Basis `hund_a`. Angular momenta are in units of $\hbar$. Rows label bra states and columns label ket states.

### 1. Input operator

$$
O=\frac{1}{2}\,(\mathrm{N}\cdot\mathrm{N}\,\mathcal P\,(E_{-2}\,[N\otimes N]^{2}_{2}+(E_{-2}\,[N\otimes N]^{2}_{2})^\dagger)+(E_{-2}\,[N\otimes N]^{2}_{2}+(E_{-2}\,[N\otimes N]^{2}_{2})^\dagger)\,\mathcal P\,\mathrm{N}\cdot\mathrm{N})
$$

### 2. Expansion and selection rules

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

### 3. Matrix elements by term

$$
M_{0}=\langle a'|j_{-1}\,j_{1}|a\rangle=-F(j,(\Omega-1),1)\,F(j,\Omega,-1)\,D(0,0,0)
$$

$$
M_{1}=\langle a'|j_{-1}\,S_{1}|a\rangle=-F(j,\Omega,1)\,F(S,\Sigma,1)\,D(1,1,0)
$$

$$
M_{2}=\langle a'|S_{-1}\,j_{1}|a\rangle=-F(S,\Sigma,-1)\,F(j,\Omega,-1)\,D(-1,-1,0)
$$

$$
M_{3}=\langle a'|S_{-1}\,S_{1}|a\rangle=-F(S,(\Sigma+1),-1)\,F(S,\Sigma,1)\,D(0,0,0)
$$

$$
M_{4}=\langle a'|j_{0}\,j_{0}|a\rangle=\Omega\,\Omega\,D(0,0,0)
$$

$$
M_{5}=\langle a'|j_{0}\,S_{0}|a\rangle=\Omega\,\Sigma\,D(0,0,0)
$$

$$
M_{6}=\langle a'|S_{0}\,j_{0}|a\rangle=\Sigma\,\Omega\,D(0,0,0)
$$

$$
M_{7}=\langle a'|S_{0}\,S_{0}|a\rangle=\Sigma\,\Sigma\,D(0,0,0)
$$

$$
M_{8}=\langle a'|j_{1}\,j_{-1}|a\rangle=-F(j,(\Omega+1),-1)\,F(j,\Omega,1)\,D(0,0,0)
$$

$$
M_{9}=\langle a'|j_{1}\,S_{-1}|a\rangle=-F(j,\Omega,-1)\,F(S,\Sigma,-1)\,D(-1,-1,0)
$$

$$
M_{10}=\langle a'|S_{1}\,j_{-1}|a\rangle=-F(S,\Sigma,1)\,F(j,\Omega,1)\,D(1,1,0)
$$

$$
M_{11}=\langle a'|S_{1}\,S_{-1}|a\rangle=-F(S,(\Sigma-1),1)\,F(S,\Sigma,-1)\,D(0,0,0)
$$

$$
M_{12}=-M_{0}+M_{1}+M_{2}-M_{3}+M_{4}-M_{5}-M_{6}+M_{7}-M_{8}+M_{9}+M_{10}-M_{11}
$$

$$
M_{13}=\langle a'|E_{-2}\,j_{1}\,j_{1}|a\rangle=F(j,(\Omega-1),-1)\,F(j,\Omega,-1)\,D(-2,0,-2)
$$

$$
M_{14}=\langle a'|E_{-2}\,j_{1}\,S_{1}|a\rangle=F(j,\Omega,-1)\,F(S,\Sigma,1)\,D(-1,1,-2)
$$

$$
M_{15}=\langle a'|E_{-2}\,S_{1}\,j_{1}|a\rangle=F(S,\Sigma,1)\,F(j,\Omega,-1)\,D(-1,1,-2)
$$

$$
M_{16}=\langle a'|E_{-2}\,S_{1}\,S_{1}|a\rangle=F(S,(\Sigma+1),1)\,F(S,\Sigma,1)\,D(0,2,-2)
$$

$$
M_{17}=\langle a'|j_{-1}\,j_{-1}\,E_{2}|a\rangle=F(j,(\Omega+1),1)\,F(j,\Omega,1)\,D(2,0,2)
$$

$$
M_{18}=\langle a'|S_{-1}\,j_{-1}\,E_{2}|a\rangle=F(S,\Sigma,-1)\,F(j,\Omega,1)\,D(1,-1,2)
$$

$$
M_{19}=\langle a'|j_{-1}\,S_{-1}\,E_{2}|a\rangle=F(j,\Omega,1)\,F(S,\Sigma,-1)\,D(1,-1,2)
$$

$$
M_{20}=\langle a'|S_{-1}\,S_{-1}\,E_{2}|a\rangle=F(S,(\Sigma-1),-1)\,F(S,\Sigma,-1)\,D(0,-2,2)
$$

$$
M_{21}=M_{13}-M_{14}-M_{15}+M_{16}+M_{17}-M_{18}-M_{19}+M_{20}
$$

$$
M_{22}=\frac{1}{2}M_{12}\,M_{21}+\frac{1}{2}M_{21}\,M_{12}
$$

### 4. Matrix assembly

Set $O=M_{22}$. In each product $(AB)_{ij}=\sum_t A_{it} B_{tj}$, sum over every retained state in the block.

Project onto parity $\epsilon$ with $O^\epsilon=U_\epsilon^\dagger O U_\epsilon$. Construct the columns of $U_\epsilon$ by normalizing the nonzero combinations $|a\rangle+\epsilon\eta(-1)^{j-S}|\bar a\rangle$ for each inversion pair. For a $\Sigma$ state, $\eta$ is the reflection parity. Otherwise $\eta=1$.

This term contributes $H_{2}=q_{D}\,O$.

## Total matrix

$$
H=H_{1}+H_{2}
$$
