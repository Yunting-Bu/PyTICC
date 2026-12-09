# Yu H₂O–H₂ PES adapter

This example adapts the short-range PIP-NN and long-range multipole H₂O–H₂
potential used by the reference `AB+CDE` implementation. The PES source,
weights, and long-range tables are intentionally not duplicated in PyTICC.

The external root must contain:

- `PES/h2oh2_shortrange_Yu/h2h2o_coordinates.f`
- `PES/h2oh2_shortrange_Yu/h2h2o_nnpes.f90`
- `PES/h2oh2_shortrange_Yu/Wa.txt` and `Wb.txt`
- `PES/h2oh2_longrange_Yu/{spl.f,long_interactions.f,get_mult_polar_disp.f}`
- the six long-range `.dat` tables in the same directory

Run the stored twelve-point benchmark with:

```bash
uv run python example/H2OH2_Yu/benchmark.py /path/to/TICC/AB+CDE
```

Run a reduced end-to-end monomer-basis, PES-projection, and propagation smoke
calculation with:

```bash
uv run python example/H2OH2_Yu/python_run.py /path/to/TICC/AB+CDE
```

The smoke calculation uses the reference H₂O and H₂ monomer potentials, but a
single-channel contracted basis and a short `8.0–8.4 bohr` propagation interval.
It verifies the software path and is not a converged cross section or rate.

Run the laptop-sized regression based on Calculation I of the paper with:

```bash
uv run python example/H2OH2_Yu/paper_minimum.py /path/to/TICC/AB+CDE
```

This calculation retains every channel open to para-H₂O `2_20` at a collision
energy of 50 cm⁻¹: `0_00`, `1_11`, `2_02`, `2_20`, and `3_13`, with
para-H₂ `(v=0,j=0)`, the exact `J=0` positive-parity block, and the full 9D Yu
interaction. It checks the reduced monomer thresholds against Table 4, verifies
S-matrix unitarity, and applies two distinct comparisons:

- The implementation regression uses an original `AB+CDE` Fortran run with the
  same `32/3` radial DVR/PODVR sizes, 18-point monomer bend quadrature,
  symmetry-reduced `3×3×8×5×6×1×6×5` interaction grid, five channels, and
  `4.5–16.0 bohr` propagation grid. The five PyTICC probabilities agree with
  this same-basis run to a maximum absolute error of `2.8e-8`; the executable
  example requires the error to remain below `1e-6`.
- The convergence comparison reads the stored large-basis Fortran output in
  `Yu_PES_test/short_PES_data/ipar1J0v0.out`. Its difference from the reduced
  calculation is reported in the CSV but is not used as an implementation
  pass/fail criterion.

The reduced quadrature and radial range are designed for a laptop. They do not
reproduce the paper's converged probabilities or the ICS summed through
`J=65`; in particular, weak-channel relative convergence is not claimed.

The interaction grid is evaluated with `(r1,r2,theta,r3)` grouped ahead of the
four external angles. The Yu wrapper therefore reuses orientation-independent
long-range multipole coefficients. On the development Mac this reduced the
21-point PES stage from about 179 s to 6.9 s without changing the probabilities;
the resident potential grid remains 10.4 MiB. Timings are machine-dependent.

The native PES uses atom order `(H,H,O,H,H)`, energy in cm⁻¹, distance in bohr,
and orientation angles in degrees. PyTICC performs the BAST-to-Cartesian
conversion and atom reordering before the wrapper call, and converts the output
to Hartree afterward. `legacy=True` only enables the permissive GNU Fortran
argument checks required to compile the original Intel-oriented NN source.
