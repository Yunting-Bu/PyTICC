# OH (²Π) + OH (²Π) capture

Prepare identical field-dressed OH monomers and use an exchange-symmetric matrix potential. Inspect capture in the M = 0 block (`reflection_symmetry=+1`), and compute capture probabilities, energy-filtered capture ICS, and capture collision rates via `pyticc.postprocess`. The matching-radius test in `tests/integration/test_oh_oh_capture.py` compares 28 and 32 bohr.

From the repository root, run

```bash
python example/OHOH_2Pi_electric/python_run.py
# Alternatively, read parameter/input.toml
python example/OHOH_2Pi_electric/input_run.py
```
