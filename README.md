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
