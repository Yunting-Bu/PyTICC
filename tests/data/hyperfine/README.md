# Hyperfine regression inputs

These small input/reference tables belong to the test suite. Tests neither run
user example scripts nor write calculated results into example directories.

- `no_duo.csv`: all 24 published frequencies from Qu, Yurchenko and Tennyson,
  JCTC **18**, 1808–1820 (2022), Table 2,
  <https://doi.org/10.1021/acs.jctc.1c01244>. These deliberately enlarged test
  constants validate the operators, rather than a physical NO fit.
- `no_fine_structure.csv`, `no_hyperfine.csv`: leading fixed-v=0 effective
  constants for 14N16O from Muller et al., JMS **310**, 92–98 (2015), Tables 4–5,
  <https://doi.org/10.1016/j.jms.2014.12.002>. The CSV comments give the raw
  PyTICC tensor mappings; higher-order/cross-v hyperfine corrections are absent.

`tests/hyperfine_models.py` constructs the effective NO and H2 monomers. Its
single-node vibrational grids serve only as fixed-v angular test models.
