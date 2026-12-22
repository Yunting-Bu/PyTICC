# Custom operators for He + OH (²Π)

Add centrifugal corrections to OH Λ doubling and couple the relative orbital angular momentum to the OH electron spin. Generate both plugins in `results/` once before running the scattering calculation.

From the repository root, run

```bash
python example/custom_tensor/generate.py
python example/custom_tensor/python_run.py
# Alternatively, read parameter/input.toml
python example/custom_tensor/input_run.py
```
