"""Compare H2O in three frames. Run without arguments to refresh results/comparison.csv."""

import argparse
import csv
from functools import cache
from pathlib import Path

import numpy as np
from loguru import logger
from python_run import h2o_radau_potential

import pyticc as ticc

HERE = Path(__file__).parent

# Load atomic masses in atomic units.
MASSES = (
    ticc.element_mass_au(symbol="H"),
    ticc.element_mass_au(symbol="O"),
    ticc.element_mass_au(symbol="H"),
)


def _solve(
    total: ticc.TotalPES, frame: str, n: int, cutoff: int, exchange: int, vibration: bool = False
) -> ticc.TriatomBasis:
    jacobi = frame == "jacobi_z"
    if jacobi:
        box = ((1.0, 5.4), (0.05, 2.5)) if vibration else ((1.4, 4.6), (0.2, 2.1))
    else:
        box = ((1.0, 3.6),) * 2 if vibration else ((1.2, 2.8),) * 2

    def potential(q: np.ndarray) -> np.ndarray:
        if not jacobi:
            return h2o_radau_potential(total_pes=total, masses=MASSES, coordinates=q)
        a, b, c = ticc.jacobi_triatom_cartesian(coordinates=q, masses=MASSES)
        return total(bonds=np.stack([np.linalg.norm(v, axis=0) for v in (a - b, b - c, c - a)]))

    # Prepare the triatomic rovibrational basis.
    return ticc.prepare_Triatom(
        potential=potential,
        r=box,
        n_dvr=(121 if vibration else 99,) * 2,
        n_podvr=(n, n),
        vmax=(n - 1, n - 1),
        masses=MASSES,
        equilibrium=(2.86, 1.11, np.pi / 2) if jacobi else (1.8, 1.8, np.deg2rad(105.0)),
        n_theta=55 if vibration else 45,
        j1max=cutoff,
        j2max=0 if vibration else 2,
        tmax=9 if jacobi and not vibration else 5,
        exchange_parity=exchange,
        energy_zero=0.0,
        embedding=frame,
        Kmax=0,
    )


def _matched(basis: ticc.TriatomBasis, j: int, sign: int, rank: int) -> float:
    indices = np.flatnonzero(basis.K0_available[(sign + 1) // 2, j])
    if rank >= indices.size:
        raise ValueError(f"Missing {basis.embedding} level at {j=}, {sign=}, {rank=}")
    return float(basis.Eint[j, indices[rank]] * ticc.AU2CM)


def _compare(total: ticc.TotalPES) -> list[tuple]:
    @cache
    def run(frame: str, n: int, cutoff: int, exchange: int, vibration: bool) -> ticc.TriatomBasis:
        return _solve(total=total, frame=frame, n=n, cutoff=cutoff, exchange=exchange, vibration=vibration)

    rows = []
    # Vary one cutoff at a time against the finest reference in the other coordinates.
    grids = [
        ("rovibration", 4, 35, 10, 34),
        ("rovibration", 4, 35, 7, 26),
        ("rovibration", 4, 25, 10, 34),
        ("rovibration", 4, 16, 10, 34),
        ("vibration", 6, 42, 12, 42),
        ("vibration", 7, 42, 15, 42),
    ]
    for series, nr, lr, nj, lj in grids:
        vibration = series == "vibration"
        for exchange in (1, -1):
            z = run(frame="bisector_z", n=nr, cutoff=lr, exchange=exchange, vibration=vibration)
            x = run(frame="bisector_x", n=nr, cutoff=lr, exchange=exchange, vibration=vibration)
            jac = run(frame="jacobi_z", n=nj, cutoff=lj, exchange=exchange, vibration=vibration)
            for j, t in np.ndindex(z.Eint.shape):
                p = 1 if z.K0_available[1, j, t] else -1
                rank = int(np.count_nonzero(z.K0_available[(p + 1) // 2, j, :t]))
                a = float(z.Eint[j, t] * ticc.AU2CM)
                b = _matched(basis=x, j=j, sign=p, rank=rank)
                c = _matched(basis=jac, j=j, sign=p, rank=rank)
                rows.append(
                    (
                        series,
                        nr,
                        lr,
                        nj,
                        lj,
                        exchange,
                        j,
                        t,
                        p,
                        *(f"{v:.10f}" for v in (a, b, c, b - a, c - a, c - b)),
                    )
                )
    return rows


def _monomer() -> None:
    pes_dir = Path(__file__).with_name("pes")

    # Load the potential energy surface.
    h2o_total = ticc.load_fortran_total_pes(sources=pes_dir / "h2o_pes.toml")

    equilibrium_values = (1.8, 1.8, float(np.deg2rad(105.0)))

    def monomer_potential(coordinates: np.ndarray) -> np.ndarray:
        return h2o_radau_potential(total_pes=h2o_total, masses=MASSES, coordinates=coordinates)

    basis = ticc.prepare_Triatom(
        potential=monomer_potential,
        r=((1.2, 2.8), (1.2, 2.8)),
        n_dvr=(99, 99),
        n_podvr=(4, 4),
        vmax=(3, 3),
        masses=MASSES,
        equilibrium=equilibrium_values,
        n_theta=31,
        j1max=25,
        j2max=12,
        tmax=29,
        Kmax=0,
        exchange_parity=-1,
        energy_zero=4609.232 * ticc.CM2AU,
    )
    radial_1 = basis.radial_1
    radial_2 = basis.radial_2
    if radial_1 is None or radial_2 is None:
        raise RuntimeError("Prepared triatomic basis has no radial PODVR data")
    print("PODVR r1 points:", np.round(radial_1.grids, 4))
    print("PODVR r2 points:", np.round(radial_2.grids, 4))
    print(f"ground energy shift: {basis.energy_shift * ticc.AU2CM:.4f} cm^-1")
    print("j2  t  Eint/cm^-1  (PyTICC, zero-based t)")
    for j2 in range(13):
        for t in range(basis.tmax + 1):
            e = basis.Eint[j2, t]
            if np.isfinite(e):
                print(f"{j2:3d} {t:3d} {e * ticc.AU2CM:12.5f}")


def main() -> None:
    """Run all comparisons or print the original ortho-H2O monomer check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--monomer", action="store_true", help="print the standalone ortho-H2O check up to j=12"
    )
    args = parser.parse_args()
    logger.disable("pyticc.basis.triatom")
    if args.monomer:
        _monomer()
        return
    total = ticc.load_fortran_total_pes(sources=HERE / "pes/h2o_pes.toml")
    rows = _compare(total=total)
    path = HERE / "results" / "comparison.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "series",
                "n_radau",
                "lmax_radau",
                "n_jacobi",
                "lmax_jacobi",
                "exchange",
                "j",
                "t",
                "K0_sign",
                "z_cm-1",
                "x_cm-1",
                "jacobi_cm-1",
                "x_minus_z_cm-1",
                "jacobi_minus_z_cm-1",
                "jacobi_minus_x_cm-1",
            )
        )
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
