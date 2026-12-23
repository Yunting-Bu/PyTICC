# PyTICC examples

Run `python example/<directory>/python_run.py` from the repository root after installing PyTICC. To work interactively, import the calculation in a notebook.

```python
from example.ArHF_electric.python_run import run

result = run(field_kv_cm=25.0, energy_cm=300.0)
print(result.Smat[0][:3, :3])
```

Every directory has a [TOML input](ArHF/parameter/input.toml). Run a short report with `python example/ArHF/input_run.py` or save the full report with `pyticc example/ArHF/parameter/input.toml -o example/ArHF/results/report.txt -q`. Add `--no-smatrix` for a channel summary. Only run trusted inputs because model files and plugins execute Python code. Generate the two plugins first for [custom_tensor](custom_tensor/README.md).

Each directory keeps the potential in `pes/`. Additional inputs belong in `parameter/` and saved calculations in `results/`. Some scripts only print a summary. The Python and TOML examples can use different basis sizes and radial grids.

Six Python scripts also demonstrate `pyticc.postprocess`: `ArHD_approx` (probability, filtered ICS, exact CC DCS, collision/thermal rates), `CaHe_3P` (probability, ICS, DCS integration check, `.ptsm` archive), `H2OH_2Pi` (half-integer $J$ ICS, energy filtering, DCS, collision rate), `ArHF_electric` (electric-field probability/ICS/DCS, `.ptsm` archive, multi-field scan with field filtering), `H3_Delves` (reactive probability/ICS/DCS in the product frame, collision rate), and `OHOH_2Pi_electric` (OH–OH elastic ICS versus electric field for M=4 with a capture boundary).

| Calculation | Python | TOML |
| --- | --- | --- |
| [Ar + CH (²Δ)](ArCH_2Delta/README.md) | [Script](ArCH_2Delta/python_run.py) | [Input](ArCH_2Delta/parameter/input.toml) |
| [Ar + HD coupling approximations](ArHD_approx/README.md) | [Script](ArHD_approx/python_run.py) | [Input](ArHD_approx/parameter/input.toml) |
| [Ar + HF](ArHF/README.md) | [Script](ArHF/python_run.py) | [Input](ArHF/parameter/input.toml) |
| [Ar + HF in a static electric field](ArHF_electric/README.md) | [Script](ArHF_electric/python_run.py) | [Input](ArHF_electric/parameter/input.toml) |
| [Ar + NO (²Π)](ArNO_3D_2Pi/README.md) | [Script](ArNO_3D_2Pi/python_run.py) | [Input](ArNO_3D_2Pi/parameter/input.toml) |
| [Ar + NO in a static electric field](ArNO_electric/README.md) | [Script](ArNO_electric/python_run.py) | [Input](ArNO_electric/parameter/input.toml) |
| [Carbon trimer vibrational levels](C3/README.md) | [Script](C3/python_run.py) | [Input](C3/parameter/input.toml) |
| [Ca (³P) + He](CaHe_3P/README.md) | [Script](CaHe_3P/python_run.py) | [Input](CaHe_3P/parameter/input.toml) |
| [Cl + H₂O](ClH2O/README.md) | [Script](ClH2O/python_run.py) | [Input](ClH2O/parameter/input.toml) |
| [H₂ + HF](H2HF/README.md) | [Script](H2HF/python_run.py) | [Input](H2HF/parameter/input.toml) |
| [H₂ + HF in a static electric field](H2HF_electric/README.md) | [Script](H2HF_electric/python_run.py) | [Input](H2HF_electric/parameter/input.toml) |
| [H₂ + OH (²Π)](H2OH_2Pi/README.md) | [Script](H2OH_2Pi/python_run.py) | [Input](H2OH_2Pi/parameter/input.toml) |
| [H₂ + H₂O](H2_H2O/README.md) | [Script](H2_H2O/python_run.py) | [Input](H2_H2O/parameter/input.toml) |
| [Reactive H + H₂ scattering](H3_Delves/README.md) | [Script](H3_Delves/python_run.py) | [Input](H3_Delves/parameter/input.toml) |
| [H + O₂ diabatic scattering](HO2_diabatic/README.md) | [Script](HO2_diabatic/python_run.py) | [Input](HO2_diabatic/parameter/input.toml) |
| [KRb + KRb capture](K2Rb2_capture/README.md) | [Script](K2Rb2_capture/python_run.py) | [Input](K2Rb2_capture/parameter/input.toml) |
| [OH (²Π) + OH (²Π) electric-field scan](OHOH_2Pi_electric/README.md) | [Script](OHOH_2Pi_electric/python_run.py) | [Input](OHOH_2Pi_electric/parameter/input.toml) |
| [Mg + NH (³Σ⁻) in a static magnetic field](MgNH_magnet/README.md) | [Script](MgNH_magnet/python_run.py) | [Input](MgNH_magnet/parameter/input.toml) |
| [Custom operators for He + OH (²Π)](custom_tensor/README.md) | [Script](custom_tensor/python_run.py) | [Input](custom_tensor/parameter/input.toml) |
