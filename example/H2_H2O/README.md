# H₂ + H₂O

Solve the positive-parity J = 0 block at 300 cm⁻¹. PyTICC takes H₂O as X and H₂ as Y. The self-contained model in `pes/model.py` uses six Lennard-Jones terms for the five atoms in H,O,H,H,H order. The small grid illustrates the interface and is unsuitable for quantitative predictions.

From the repository root, run

```bash
python example/H2_H2O/python_run.py
# Alternatively, read parameter/input.toml
python example/H2_H2O/input_run.py
```

The script writes the two-channel scattering matrix to `results/smatrix.csv`.

## Optional Yu surface

Run `python example/H2_H2O/yu_run.py /path/to/AB+CDE` for a single-channel check at 50 cm⁻¹ over 8.0–8.4 bohr. The wrapper in `pes/` reorders atoms to H,H,O,H,H. The example compiles only the seven network routines used by the Cartesian wrapper and leaves the external sources unchanged. Supply the original external files under the given root.

- `H2Opotential.f`
- `PES/h2oh2_shortrange_Yu/` with `h2h2o_coordinates.f`, `h2h2o_nnpes.f90`, `Wa.txt` and `Wb.txt`
- `PES/h2oh2_longrange_Yu/` with `spl.f`, `long_interactions.f`, `get_mult_polar_disp.f` and the six data tables
