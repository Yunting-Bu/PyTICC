"""Check custom Stark and Zeeman terms against the built-in operators."""

import numpy as np

import pyticc as ticc
from pyticc.tensor import derive


def run() -> None:
    """Compare level energies at positive, negative and zero field."""
    # Prepare a model rotor and a spin-1/2 atom.
    rotor = ticc.prepare_diatom(
        potential=lambda r: 0.13 * (r - 2.0) ** 2,
        mass=1000.0,
        r=(1.0, 3.0),
        n_dvr=40,
        n_podvr=4,
        vmax=0,
        jmax=3,
    )
    atom = ticc.prepare_atom(L=0, S=0.5, j_levels=(0.5,), level_energies=(0.0,))

    # Bind the permanent dipole and scalar and anisotropic polarizabilities.
    stark = derive(basis="Electric", operator="-mu*E*C(1) - E**2*(a0 + a2*C(2))/2")
    electric = stark.bind(parameters={"mu": 0.3, "a0": 4.0, "a2": 2.0})
    response = ticc.ElectricResponseTable(
        r=np.linspace(0.5, 3.5, 5),
        mu_z=np.full(5, 0.3),
        alpha_xx=np.full(5, 3.0),
        alpha_zz=np.full(5, 6.0),
    )

    # Bind the electron-spin Zeeman term in atomic units.
    zeeman = derive(basis="Magnetic", operator="c*B*Sz")
    magnetic = zeeman.bind(parameters={"c": ticc.BOHR_MAGNETON_AU * ticc.G_ELECTRON_FREE})

    # Compare every block in the same absolute energy convention.
    for strength in (-50.0, 0.0, 50.0):
        e = ticc.prepare_electric(monomer=rotor, strength=strength, unit="kV/cm", field_terms=electric)
        ref_e = ticc.prepare_electric(monomer=rotor, strength=strength, unit="kV/cm", response=response)
        b = ticc.prepare_magnetic(monomer=atom, strength=strength, unit="G", field_terms=magnetic)
        ref_b = ticc.prepare_magnetic(monomer=atom, strength=strength, unit="G", constants=ticc.AtomZeemanConstants())
        for model, reference, unit in ((e, ref_e, "kV/cm"), (b, ref_b, "G")):
            error = max(float(np.max(abs(x.energies - y.energies))) for x, y in zip(model.blocks, reference.blocks, strict=True))
            print(f"{strength:+g} {unit}   max |dE| = {error:.3e} Eh")
            if error > 1e-13:
                raise AssertionError("Custom and built-in energies disagree")


if __name__ == "__main__":
    run()
