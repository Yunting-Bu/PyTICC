# Ar + HF in a static electric field

Compute the M = 0 S matrix at 50 kV/cm and a total energy of 300 cm⁻¹. In a notebook, call `run(field_kv_cm=25.0)` to change the field or `run_field_scan()` for a multi-field scan. The script writes `results/smatrix.csv` and `results/smatrix.ptsm`, and demonstrates `pyticc.postprocess` probability, isotropic/beam-aligned ICS, DCS, collision rate, and field-filtered scan ICS.

From the repository root, run

```bash
python example/ArHF_electric/python_run.py
# Alternatively, read parameter/input.toml
python example/ArHF_electric/input_run.py
```
