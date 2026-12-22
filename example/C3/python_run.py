"""Compute low-lying vibrational levels of carbon trimer."""

import numpy as np

import pyticc as ticc

if __package__:
    from .pes.model import MASSES, RE, potential
else:
    from pes.model import MASSES, RE, potential


def run(n: int = 5, lmax: int = 20, j: int = 0, exchange: int = 1) -> ticc.TriatomBasis:
    """Solve with PyTICC using a common absolute energy zero."""
    # Prepare the triatomic rovibrational basis.
    return ticc.prepare_Triatom(
        potential=potential,
        r=((1.95, 3.05),) * 2,
        n_dvr=(100, 100),
        n_podvr=(n, n),
        vmax=(n - 1, n - 1),
        masses=MASSES,
        equilibrium=(RE, RE, np.pi),
        n_theta=100,
        j1max=lmax,
        j2max=j,
        tmax=24,
        exchange_parity=exchange,
        energy_zero=0.0,
        embedding="bisector_x",
    )


if __name__ == "__main__":
    C3 = run()
    print(ticc.report.rovib_levels(basis=C3))
