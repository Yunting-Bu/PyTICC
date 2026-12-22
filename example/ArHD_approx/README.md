# Ar + HD coupling approximations

Compare exact CC, NNCC and CS probabilities for HD (v = 0, j = 5) → (v = 0, j = 2) at J = 5 and negative parity. The script uses `pyticc.postprocess` for probabilities, collision-energy-filtered ICS, exact CC DCS, collision rates, and thermal rates, and saves the collision-energy scan to `results/probability.png`.

From the repository root, run

```bash
python example/ArHD_approx/python_run.py
# Alternatively, read parameter/input.toml
python example/ArHD_approx/input_run.py
```

The TOML input runs one method at a time. Set `[approximation].method` to `"exact"`, `"nncc"` or `"cs"`. Collision energies are relative to the specified incident HD level.
