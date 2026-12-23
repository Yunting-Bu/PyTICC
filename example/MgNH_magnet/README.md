# Mg + NH (³Σ⁻) in a static magnetic field

Calculate fixed-$(M, P)$ scattering of Mg($^1S$) + NH($X\,^3\Sigma^-$) at $B = 10\text{ G}$ on the Soldán et al. (2009) *ab initio* RKHS surface (`pes/pot-Mg_NH.data`). State-to-state integral cross sections summed over $M = -2 \dots 4$ and $P = \pm 1$ are compared against MOLSCAT 2025 (`molscat-Mg_NH`) in `results/comparison.csv`.

From the repository root, run

```bash
python example/MgNH_magnet/python_run.py
# Alternatively, read parameter/input.toml
python example/MgNH_magnet/input_run.py
```

For a scan, replace `strength = 10.0` with `strengths = [-10.0, 0.0, 10.0]` in the magnetic table.
The example's `incident_channel` table selects the same NH projection ($m_Y=+1$) and $L=2$ at each field.
An integer selects a zero-based threshold rank that can change physical identity.
Within each projection and parity block, `alpha` counts levels in increasing energy order from zero.
For overlap-based tracking at crossings, pass a custom selector to the Python scan API.
