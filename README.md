![](pyticc-logo.svg)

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
| `A+BC_electric` | Atom–diatom scattering with a structureless, fine-structure or hyperfine-resolved atom and a Stark-dressed diatom. Two-dimensional BF potential projection, exact CC |
| `AB+CD_electric` | Two Stark-dressed diatoms with optional hyperfine structure and identical-molecule exchange symmetry. Five-dimensional BF potential projection, exact CC |
| `A+BC_magnetic` | Zeeman-dressed atom and diatom with optional hyperfine structure. Two-dimensional BF projection and exact CC at fixed M and parity. [Mg + NH example](example/MgNH_magnet/README.md) |
| `AB+CD_magnetic` | Two Zeeman-dressed diatoms with optional hyperfine structure and identical-molecule exchange symmetry. Five-dimensional BF projection and exact CC |
| `A+BC_Delves` | Three-arrangement reactive scattering in Delves hyperspherical coordinates |
| `AB+CD` | Full-dimensional rovibrational scattering of two diatoms; exact CC, CS, and NNCC; identical-molecule exchange with exact CC |
| `A+BCD` | Full-dimensional atom--triatom scattering in Radau coordinates with contracted triatom rovibrational states |
| `ABC+DE` | Full-dimensional triatom--diatom scattering with streamed 9D PES projection; exact CC, CS, and NNCC |

### Preparing monomers

| System | Function | Return type |
| --- | --- | --- |
| Atom | `prepare_atom` | `Monomer` |
| Diatom, single electronic term | `prepare_diatom` | `Monomer` |
| Diatom, coupled electronic states | `prepare_diabatic_diatom` | `DiabaticDiatom` |
| Triatomic molecule | `prepare_triatom` | `Triatom` |
| Delves reactive scattering | `prepare_delves` | `Delves` |
| Atom or diatom in an electric field | `prepare_electric` | `Electric` |
| Atom or diatom in a magnetic field | `prepare_magnetic` | `Magnetic` |


Other features:

- Sine DVR and PODVR diatom bases, plus contracted internal triatom bases.
- Python PES callbacks and compiled Fortran loaders for scalar, diabatic, signed-$\Lambda$, and total-triatom surfaces.
- Radial PES batching, multiprocessing, and reusable `PotentialGrid` caches.
- JAX 64-bit LogD propagation on CPU and NVIDIA GPU, with energy and channel blocking.
- Channel thresholds, open/closed-channel metadata, S matrices, and text reports.
- Post-processing (`pyticc.postprocess`) for transition/capture probabilities, ICS, exact SF, external-field and Delves DCS, collision/thermal rate coefficients, energy/field/partial-wave filtering, and pickle-free S-matrix archiving (`save_smatrix` / `load_smatrix`).
- [Custom axial Stark and Zeeman operators](example/custom_tensor/field_run.py) for single fields and field-strength scans.
- Exportable monomer and pair plugins. Field-independent scalar interactions can also be used in electric and magnetic scattering and field scans. See the [permanent dipole example](example/custom_tensor/field_pair.py).

## Quick start

After running `./install.sh`, you can run calculations from any directory
without manually activating `.venv`:

```bash
pyticc example/ArHF_electric/parameter/input.toml    # run a TOML input directly
pyticc example/ArHF/python_run.py          # run a Python script in PyTICC's environment
pyticc-python my_script.py                 # invoke PyTICC's Python interpreter directly
pyticc ui                                  # launch the terminal interface (or `pyticc-ui`)
pyticc info                                # check JAX devices and Fortran tools
```

Or use the Python API directly :

```python
import pyticc as ticc

result = ticc.run(source="example/ArHF_electric/parameter/input.toml")
print(ticc.report.smatrix(result=result))
```

Browse the [example index](example/README.md) for scripts, input files and notebook usage.

## Installation

### One-click installation (recommended)

Run the installer from the repository root on macOS or Linux:

```bash
./install.sh
```

The installer automatically installs `uv` if needed, detects CPU vs. NVIDIA
CUDA (`cuda12` / `cuda13`) on Linux, syncs a single unified `.venv` (with
`fortran`, `ui`, and `examples` extras), and installs global commands
(`pyticc`, `pyticc-python`, `pyticc-ui`) into `~/.local/bin`.

Common options:

```bash
./install.sh --cpu          # force CPU-only backend
./install.sh --cuda12       # force CUDA 12 on Linux (driver >= 525)
./install.sh --cuda13       # force CUDA 13 on Linux (driver >= 580)
./install.sh --no-ui        # skip the terminal interface extra
./install.sh --uninstall    # remove global commands from ~/.local/bin
```

### Manual installation with `uv`

Install the CPU backend on macOS or Linux:

```bash
uv sync --extra fortran --extra ui
```

For compiled PES examples, a system Fortran compiler such as GFortran is also
required. On Linux with an NVIDIA GPU, add one CUDA extra (CUDA 12 and CUDA 13
are mutually exclusive):

```bash
uv sync --extra fortran --extra cuda12  # NVIDIA driver 525 or newer
uv sync --extra fortran --extra cuda13  # NVIDIA driver 580 or newer
```

Set `device = "gpu"` to treat a missing GPU as an error, or `device = "auto"`
to fall back to the CPU.

## Documentation

The optional [terminal interface](ui/README.md) supports mouse and keyboard
operation locally or over SSH. Open an example or native TOML input to edit
parameters, generate energies, run the calculation and inspect reports.
Open a `.ptsm` archive to select states and export probabilities, cross
sections and rates as CSV.
After `./install.sh`, launch it anywhere with:

```bash
pyticc ui
# or
pyticc-ui
```

See the [User Manual](docs/manual.pdf) for array shapes, units, and limitations.
