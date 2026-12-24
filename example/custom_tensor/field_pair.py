"""Compare permanent dipole interactions from an exported tensor and a direct PES."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import pyticc as ticc
from pyticc.plugins import load_plugin
from pyticc.scattering.energy_transfer.electric_bf import build_hamiltonian
from pyticc.tensor import derive


def radial(R: float) -> float:
    """Return the dipole product divided by R cubed in Hartree."""
    return 0.01 / R**3


def direct(R: float, coords: np.ndarray) -> np.ndarray:
    """Evaluate the dipole interaction on the angular grid."""
    x, y, phi = coords[2:]
    return radial(R) * (np.sin(x) * np.sin(y) * np.cos(phi) - 2 * np.cos(x) * np.cos(y))


def run() -> None:
    """Compare channel matrices with a common field-dressed basis."""
    # Prepare a model rotor in atomic units.
    rotor = ticc.prepare_diatom(
        potential=lambda r: 0.13 * (r - 2.0) ** 2,
        mass=1000.0,
        r=(1.0, 3.0),
        n_dvr=40,
        n_podvr=4,
        vmax=0,
        jmax=1,
    )

    # Export into disposable directories so the example can be repeated.
    with TemporaryDirectory() as directory:
        root = Path(directory)
        stark = derive(basis="Electric", operator="-mu*E*C(1)")
        pair = derive(basis="DiatomDiatom_FS", operator="-sqrt(6)*d(R)*dot(C(2,R),T(2,mu_X,mu_Y))")
        stark.export(path=root / "stark")
        pair.export(path=root / "pair")
        field_terms = load_plugin(path=root / "stark", parameters={"mu": 0.1})
        interaction_terms = load_plugin(path=root / "pair", parameters={"d": radial})

    # Use the same dressed monomer for both partners.
    d = ticc.prepare_electric(monomer=rotor, strength=50.0, unit="kV/cm", field_terms=field_terms)
    zero = ticc.PESWrapper(interaction=lambda R, coords: np.zeros_like(coords[0]))
    common = dict(monomer_X=d, monomer_Y=d, M=0, lmax=2, reduced_mass=2000.0)
    model = ticc.build_system(**common, potential=zero, interaction_terms=interaction_terms)
    reference = ticc.build_system(**common, potential=ticc.PESWrapper(interaction=direct))

    # Compare every matrix element at R = 5 bohr.
    grid = dict(n_theta_X=5, n_theta_Y=5, n_phi=8)
    v = build_hamiltonian(system=model, **grid).V(R=5.0)
    ref = build_hamiltonian(system=reference, **grid).V(R=5.0)
    print(f"{len(v)} channels, max |V - V_ref| = {np.max(np.abs(v - ref)):.3e} Eh")
    np.testing.assert_allclose(v, ref, atol=1e-15, rtol=0.0)


if __name__ == "__main__":
    run()
