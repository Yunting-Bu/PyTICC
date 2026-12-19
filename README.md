# PyTICC

Time-independent quantum scattering in Python, NumPy, and JAX. PyTICC treats
rovibrational, electronic, and fine-structure inelastic scattering and
short-range capture for atom--atom, atom--molecule, and molecule--molecule
systems.

## Features

| System | Capabilities |
| --- | --- |
| `A+BC` | Full-dimensional single-surface inelastic scattering; exact CC, CS, and NNCC |
| `A+BC_diabatic` | Coupled electronic, vibrational, and rotational motion on real symmetric diabatic surfaces; exact CC |
| `spin_resolved` | Field-free atom–atom, atom–diatom, and diatom–diatom scattering with fine or hyperfine structure, scalar or matrix potentials, and magnetic dipole interactions |
| `A+BC_electric` | Atom–diatom scattering with a structureless or fine-structure atom and a Stark-dressed diatom. Two-dimensional BF potential projection, exact CC |
| `AB+CD_electric` | Two Stark-dressed diatoms with optional identical-molecule exchange symmetry. Five-dimensional BF potential projection, exact CC |
| `A+BC_Delves` | Three-arrangement reactive scattering in Delves hyperspherical coordinates |
| `AB+CD` | Full-dimensional rovibrational scattering of two diatoms; exact CC, CS, and NNCC; identical-molecule exchange with exact CC |
| `A+BCD` | Full-dimensional atom--triatom scattering in Radau coordinates with contracted triatom rovibrational states |
| `ABC+DE` | Full-dimensional triatom--diatom scattering with streamed 9D PES projection; exact CC, CS, and NNCC |

Fixed-arrangement and Delves calculations support ordinary inelastic/reactive
inner boundaries and incoming-wave capture boundaries:

```python
ticc.Propagation(mode="inelastic")
ticc.Propagation(mode="capture")
```

Other features:

- Sine DVR and PODVR diatom bases, plus contracted internal triatom bases.
- Python PES callbacks and compiled Fortran loaders for scalar, diabatic, signed-$\Lambda$, and total-triatom surfaces.
- Radial PES batching, multiprocessing, and reusable `PotentialGrid` caches.
- JAX 64-bit LogD propagation on CPU and NVIDIA GPU, with energy and channel blocking.
- Channel thresholds, open/closed-channel metadata, S matrices, and text reports.
- [Custom tensor operators and analytic derivations](docs/tensor_zh.md) for monomers and field-free atom–atom, atom–diatom and diatom–diatom FS/HFS channels.

## Quick start

After installation, run the [Ar–HF input](example/ArHF_electric/input.toml)
from the repository root. This example requires a Fortran compiler and the
`fortran` extra.

```python
import pyticc as ticc

result = ticc.run("example/ArHF_electric/input.toml")
print(ticc.report.smatrix(result))
```

TOML supports `A+BC`, `A+BC_diabatic`, `AB+CD`, `spin_resolved`, and both
electric-field systems. For field-free spin-resolved inputs, supply the PES
with `ticc.run(path, pes=pes)`. The Python workflow is
`build_ScattSystem` → `prepare_potential` → `solve`. The builder infers the
system from the monomer bases.

### Static electric response

For each diatom, supply a response CSV in atomic units with at least two distinct
bond lengths in bohr. Use `response_csv` for A+BC and `response_X_csv` or
`response_Y_csv` for AB+CD under `[electric]`. A minimal table is

```csv
r,mu
1.0,0.60
3.0,0.65
```

`mu_z` is also accepted for the permanent dipole. Add any of `alpha_xx`,
`alpha_zz`, `beta_zzz`, and `beta_xxz` to include those components. Omitted
columns contribute zero. Provide numeric values in every supplied column.
**Existing tables with nonzero higher responses now activate those terms.**
To reproduce a dipole-only calculation, keep just `r,mu_z` and, for resolved
tables, `two_lambda`.

With $x=\cos\theta$ between the molecular axis and the field, the diagonal response is

$$
H_S=-\mathcal E\mu_z x
-\frac{\mathcal E^2}{2}[\alpha_{xx}(1-x^2)+\alpha_{zz}x^2]
-\frac{\mathcal E^3}{6}[\beta_{zzz}x^3+3\beta_{xxz}x(1-x^2)].
$$

For $\Pi$ states, optional `alpha_xx_off` and `beta_xxz_off` give the real
$\langle+1|\alpha_{xx}|-1\rangle$ and $\langle+1|\beta_{xxz}|-1\rangle$
in the signed electronic basis. In the molecular $xz$ plane the coupling is

$$
(H_S)_{+,-}=-\frac{1-x^2}{2}
\left(\mathcal E^2\alpha_{xx}^{\rm off}+\mathcal E^3 x\beta_{xxz}^{\rm off}\right).
$$

These terms have $q=\pm2$ and ranks 2 and 3, respectively. Use the same
electronic phase convention as the fine-structure and interaction matrices.
For signed $\Lambda$ tables, repeat the dipole and off-diagonal entries for
both partners. Diagonal induced components are averaged. No off-diagonal
response is inferred from their difference. The [OH–OH model](example/OHOH_2Pi_electric/python_run.py)
illustrates a conversion assuming real $\Pi_x,\Pi_y$ input states.
The atom and the interaction potential remain field independent.

## Installation

Install the CPU backend on macOS or Linux:

```bash
uv sync
```

For compiled PES examples, install a Fortran compiler such as GFortran and
run `uv sync --extra fortran`.

On Linux with an NVIDIA GPU, select one CUDA backend (CUDA 12 and CUDA 13 are
mutually exclusive):

```bash
uv sync --extra cuda12  # NVIDIA driver 525 or newer
uv sync --extra cuda13  # NVIDIA driver 580 or newer
```

Pass the same extra to `uv run`. Set `device = "gpu"` to treat a missing GPU as
an error, or `device = "auto"` to fall back to the CPU.

## Documentation

The optional [terminal interface](ui/) supports mouse and keyboard
operation locally or over SSH, with project/file selection, monomer levels,
Python-generated energies, live calculation progress and S-matrix exports:

```bash
uv sync --project ui --python 3.11 --extra fortran
uv run --project ui --extra fortran pyticc-ui
```

See the [Chinese API reference](docs/API_zh.md) for array shapes, units, and
limitations.
