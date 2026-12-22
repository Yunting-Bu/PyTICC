# Ca (³P) + He

Prepare Ca with three fine-structure levels and He with j = 0. Solve the J = 1, negative-parity block using the analytic potential in `pes/model.py`, then compute probabilities, ICS, DCS (checked against ICS), collision rates, and a `.ptsm` S-matrix archive round-trip via `pyticc.postprocess`.

From the repository root, run

```bash
python example/CaHe_3P/python_run.py
# Alternatively, read parameter/input.toml
python example/CaHe_3P/input_run.py
```
