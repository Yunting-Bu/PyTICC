# Custom tensor operators

## Static electric and magnetic fields

Run `python example/custom_tensor/field_run.py` to compare a model rotor's dipole and polarizability terms and a spin-1/2 atom's Zeeman term against the built-in operators at negative, zero and positive fields. This example runs directly in memory.

## Two polar rotors

Run `python example/custom_tensor/field_pair.py` from the repository root. The script exports and reloads a Stark plugin and an electric dipole pair plugin. It checks all 36 channels against direct angular integration of the dipole interaction at 5 bohr. The temporary plugin directories are removed on exit. To keep an exported kernel, call `.export(path=...)` with a new directory outside the temporary directory.

## He + OH (²Π)

Add centrifugal corrections to OH Λ doubling and couple the relative orbital angular momentum to the OH electron spin. Generate both plugins in `results/` once before running the scattering calculation.

From the repository root, run

```bash
python example/custom_tensor/generate.py
python example/custom_tensor/python_run.py
# Alternatively, read parameter/input.toml
python example/custom_tensor/input_run.py
```
