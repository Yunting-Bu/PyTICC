# Source of Mg + NH (X ³Σ⁻) potential data and benchmark reference

- **Ab initio potential data (`pot-Mg_NH.data`)**:
  - P. Soldán, P. S. Żuchowski, and J. M. Hutson, *Prospects for sympathetic cooling of polar molecules: NH with alkali-metal and alkaline-earth atoms — a new hope*, Faraday Discuss. **142**, 191–201 (2009);
  - A. O. G. Wallis and J. M. Hutson, *Production of ultracold NH molecules by sympathetic cooling with Mg*, Phys. Rev. Lett. **103**, 183201 (2009).
  - Obtained from the MOLSCAT repository (`data/pot-Mg_NH.data`, <https://github.com/molscat/molscat>, GPL-3.0).
- **MOLSCAT reference cross sections (`molscat-Mg_NH.input` / `molscat-Mg_NH.output`)**:
  - J. M. Hutson and C. R. Le Sueur, *MOLSCAT: a program for non-reactive quantum scattering calculation on atomic and molecular collisions*, Version 2025.0 (<https://github.com/molscat/molscat>); Comput. Phys. Commun. **241**, 9–18 (2019).
- **Interpolation (`model.py`)**:
  - Reproducing-kernel Hilbert-space (RKHS, $n=3, m=5$, T.-S. Ho & H. Rabitz, *J. Chem. Phys.* **104**, 2584, 1996) radial interpolation combined with 9-point Gauss–Lobatto Legendre projection ($\lambda = 0 \dots 6$) in pure Python/NumPy.
