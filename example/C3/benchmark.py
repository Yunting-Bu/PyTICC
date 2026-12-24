"""Matrix-free products from PyTICC angular blocks and radial DVR for 12C3."""

from dataclasses import replace

import numpy as np
from pes.model import MASSES, RE, potential
from python_run import run as solve
from scipy.sparse.linalg import LinearOperator, eigsh

import pyticc as ticc
from pyticc.basis.dvr import build_sine_dvr
from pyticc.basis.podvr import VibPODVR, build_VibPODVR
from pyticc.basis.triatom import _adapted_qn, _symmetry_transform, _unsym_qn
from pyticc.matrix.triatom import get_hmat_triatom_unsym, prepare_triatom_hamiltonian


def levels(
    n: int,
    lmax: int,
    j: int,
    p: int,
    exchange: int = 1,
    k: int = 5,
    ng: int = 100,
    box: tuple[float, float] = (1.95, 3.05),
    primitive: int = 100,
    wall: float = 0.1,
) -> np.ndarray:
    """Return k absolute eigenvalues in cm^-1 for a K=0 parity/exchange block."""

    def pes(q):
        return potential(q=q, wall=wall)

    def reference(r):
        return pes(q=np.stack((r, 0 * r + RE, 0 * r + np.pi)))

    radial = build_VibPODVR(
        dvr=build_sine_dvr(a=box[0], b=box[1], n_dvr=primitive, mass=MASSES[0], potential=reference),
        n_podvr=n,
        vmax=n - 1,
    )
    data = prepare_triatom_hamiltonian(
        potential=pes,
        radial_1=radial,
        radial_2=radial,
        masses=MASSES,
        equilibrium=(RE, RE, np.pi),
        n_theta=ng,
        j1max=lmax,
        embedding="bisector_x",
    )
    h = (radial.wavefunctions * radial.energies) @ radial.wavefunctions.T
    b = 1 / (2 * MASSES[0] * radial.grids**2)
    # Extract the two angular matrices exactly by linearity in B and C.
    unit = VibPODVR(grids=np.ones(1), energies=np.zeros(1), wavefunctions=np.ones((1, 1)))
    q = _unsym_qn(j2=j, j1max=lmax, vmax_1=0, vmax_2=0)
    a = _adapted_qn(j2=j, K=0, j1max=lmax, vmax_1=0, vmax_2=0, parity_block_sign=p, exchange_parity=0)
    u = _symmetry_transform(unsym_qn=q, adapted_qn=a, K=0, parity_block_sign=p, exchange_parity=0)

    def angular(x, y):
        probe = replace(
            data,
            radial_1=unit,
            radial_2=unit,
            V_res=np.zeros((1, 1, ng)),
            B=np.array([[x]]),
            C=np.array([[y]]),
        )
        return u.T @ get_hmat_triatom_unsym(data=probe, j2=j, qn=q, embedding="bisector_x") @ u

    t1, t2 = angular(x=1.0, y=0.0), angular(x=0.0, y=1.0)
    groups = []
    size = 0
    for m in np.unique(a[:, 1]):
        ix = np.flatnonzero(a[:, 1] == m)
        sign = exchange * p * (-1) ** int(j + m)
        r, s = np.triu_indices(n, 0 if sign == 1 else 1)
        scale = np.where(r == s, 1.0, 1 / np.sqrt(2))
        ang = np.sqrt(data.theta_weights)[:, None] * data.angular[m][:, a[ix, 0]]
        count = len(ix) * len(r)
        groups.append((ix, sign, r, s, scale, ang, data.V_res[r, s], slice(size, size + count)))
        size += count

    def apply(vec):
        w = np.zeros((len(a), n, n))
        out = np.empty(size)
        for ix, sign, r, s, scale, ang, v, sl in groups:
            c = vec[sl].reshape(len(ix), -1)
            y = c * scale
            w[ix[:, None], r, s] = y
            w[ix[:, None], s, r] = sign * y
            out[sl] = (ang.T @ ((ang @ c) * v.T)).ravel()
        y = h @ w + w @ h.T
        y += (t1 @ w.reshape(len(a), -1)).reshape(w.shape) * b[:, None]
        y += (t2 @ w.reshape(len(a), -1)).reshape(w.shape) * b
        for ix, _sign, r, s, scale, _ang, _v, sl in groups:
            out[sl] += (y[ix[:, None], r, s] / scale).ravel()
        return out

    op = LinearOperator((size, size), matvec=apply, dtype=float)
    vals, vecs = eigsh(op, k=k, which="SA", tol=1e-11, v0=np.random.default_rng(8).normal(size=size))
    assert (
        max(np.linalg.norm(apply(vec=c) - e * c) for e, c in zip(vals, vecs.T, strict=True)) * ticc.AU2CM
        < 1.0e-5
    )
    return vals * ticc.AU2CM


def check_dense() -> float:
    """Compare with the standard PyTICC solver in the identical small PODVR basis."""
    errors = []
    direct = solve(n=3, lmax=25, j=2)
    for j in range(3):
        for p in (1, -1):
            mask = direct.K0_available[(p + 1) // 2, j]
            ref = direct.Eint[j, mask][:4] * ticc.AU2CM
            if ref.size:
                errors.extend(abs(levels(n=3, lmax=25, j=j, p=p, k=ref.size) - ref))
    np.testing.assert_array_less(errors, 1e-7)
    return max(errors)


def main() -> None:
    """Generate convergence and benchmark tables for the Table III potential."""
    import csv
    from pathlib import Path

    directory = Path(__file__).parent / "results"
    directory.mkdir(exist_ok=True)
    print("Dense cross-check, max error (cm^-1)", check_dense(), flush=True)
    rows = []
    spectra = []
    for n, lmax, ng, wall in [
        (26, 56, 110, 0.10),
        (32, 70, 140, 0.10),
        (38, 84, 168, 0.10),
        (32, 70, 140, 0.16),
    ]:

        def block(j, p, exchange, count, n=n, lmax=lmax, ng=ng, wall=wall):
            e = levels(
                n=n,
                lmax=lmax,
                j=j,
                p=p,
                exchange=exchange,
                k=count,
                ng=ng,
                box=(1.55, 3.20),
                primitive=n,
                wall=wall,
            )
            for index, value in enumerate(e):
                spectra.append((n, lmax, ng, wall, j, p, exchange, index, f"{value:.9f}"))
            return e

        base = block(j=0, p=1, exchange=1, count=10)
        zpe = base[0]
        anti = block(j=0, p=1, exchange=-1, count=2) - zpe
        pi_a = block(j=1, p=1, exchange=1, count=2) - zpe
        pi_b = block(j=1, p=-1, exchange=-1, count=2) - zpe
        rot = block(j=2, p=1, exchange=1, count=11) - zpe
        # Eq. (2.2), J=|l|=1. Averaging the two partners cancels Eq. (2.3).
        g2 = (pi_a[0] + pi_b[0]) / 2 - 0.44243 + 2.349e-6 - 2.49e-10
        targets = [
            ("ZPE", zpe, 1705.06),
            ("010 G estimate", g2, 63.26),
            ("020 lmax=0", base[1] - zpe, 132.84),
            ("100", base[7] - zpe, 1224.57),
            ("001", anti[0], 2039.60),
            ("120 lmax=0", base[9] - zpe, 1404.87),
            ("021 lmax=0", anti[1], 2134.40),
            ("000 J=2", rot[0], 6 * 0.43063 - 36 * 1.537e-6 + 216 * 1.77e-10),
        ]
        for i, ref in enumerate((1.75, 1.26, 0.97, 0.77, 0.63), 1):
            targets.append((f"J=2 splitting v2={2 * i}", rot[2 * i] - rot[2 * i - 1], ref))
        for name, val, ref in targets:
            rows.append((n, lmax, ng, wall, name, f"{val:.9f}", f"{ref:.9f}", f"{val - ref:.9f}"))
        print(n, wall, [(name, round(v, 6)) for name, v, _ in targets], flush=True)
    for name, fields, data in [
        ("comparison", "quantity,calculated_cm-1,paper_cm-1,difference_cm-1", rows),
        ("levels", "J,K0_sign,exchange,index,absolute_cm-1", spectra),
    ]:
        with (directory / (name + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("n_radial,lmax,n_theta,wall_Eh," + fields).split(","))
            writer.writerows(data)


if __name__ == "__main__":
    main()
