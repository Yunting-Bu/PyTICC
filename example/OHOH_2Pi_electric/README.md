# OH (²Π) + OH (²Π) in an electric field

Run from the repository root.

```bash
python example/OHOH_2Pi_electric/python_run.py
python example/OHOH_2Pi_electric/input_run.py
```

The Python script scans 115 fields from 0 to 10 kV/cm and writes
`results/ics.csv`. The TOML example reports four fields. Both use
`scan_electric` at 100 µK above the upper stretched pair threshold.
The TOML entrance index 39 applies to this basis only.

![Elastic ICS for M = 4](plots/ics.png)

The calculation uses the [Yu et al. long-range interaction](https://doi.org/10.1021/jacsau.5c00966)
and an absorbing boundary at 25 bohr. The symmetric M = 4 contribution
with L ≤ 2 illustrates the oscillations qualitatively. Higher partial waves
can change peak heights and positions.
