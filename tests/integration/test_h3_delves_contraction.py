import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pyticc.basis.delves import build_delves_channels
from pyticc.basis.monomer.delves import build_delves_diatom_basis
from pyticc.matrix.delves.geometry import asymptotic_potential
from pyticc.matrix.delves.surface import get_delves_reference_basis, get_surface_matrices_delves, solve_surface_delves
from pyticc.pes.total import TotalPES
from pyticc.propagation.config import Propagation
from pyticc.propagation.grid import build_radial_sectors
from pyticc.scattering.reactive.delves import DelvesHamiltonian, DelvesSurface
from pyticc.scattering.solver import solve

ABC_DIR = Path("/Users/byt/software/TICC/ABC_reac")
EXAMPLE = Path(__file__).resolve().parents[2] / "example" / "H3_Delves" / "pes"
pytestmark = pytest.mark.skipif(
    not (ABC_DIR / "abc.f").is_file() or shutil.which("gfortran") is None, reason="ABC Fortran sources/compiler unavailable"
)


@pytest.fixture(scope="module")
def fortran_reference(tmp_path_factory: pytest.TempPathFactory):
    directory = tmp_path_factory.mktemp("h3_delves_contraction")
    wrapper = directory / "bkmp2_grid.f90"
    wrapper.write_text("""
subroutine bkmp2_grid(n, bonds, values) bind(c)
    use iso_c_binding
    implicit none
    integer(c_int), value :: n
    real(c_double), intent(in) :: bonds(3,n)
    real(c_double), intent(out) :: values(n)
    real(c_double) :: energy(1,1), point(3)
    integer :: i
    do i=1,n
        point = bonds(:,i)
        call pot0(1,energy,point)
        values(i)=energy(1,1)
    end do
end subroutine bkmp2_grid
""")
    library_path = directory / ("bkmp2.dylib" if sys.platform == "darwin" else "bkmp2.so")
    subprocess.run(
        ["gfortran", "-std=legacy", "-O2", "-shared", "-fPIC", str(EXAMPLE / "bkmp2.f"), str(wrapper), "-o", str(library_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    library = ctypes.CDLL(str(library_path))
    grid = library.bkmp2_grid
    array_type = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
    grid.argtypes = [ctypes.c_int, array_type, array_type]
    grid.restype = None

    def potential(bonds: np.ndarray) -> np.ndarray:
        values = np.empty(bonds.shape[1], dtype=np.float64)
        grid(bonds.shape[1], np.asfortranarray(bonds), values)
        return values

    source = (ABC_DIR / "abc.f").read_text()
    before_frames = "         call getrec (y,n,nrg)\n         call frames (y,z,cro,jlev,klev,llev,+1)"
    dump_logD = """         call getrec (y,n,nrg)
         write (97,*) n
         do jdump=1,n
            write (97,*) (y(idump,jdump),idump=1,n)
         enddo
         call frames (y,z,cro,jlev,klev,llev,+1)"""
    before_probabilities = "         endif\nc\nc        cumulative reaction probabilities"
    dump_S = """         endif
         write (98,*) n
         do jdump=1,n
            write (98,*) (x(idump,jdump),y(idump,jdump),idump=1,n)
         enddo
c
c        cumulative reaction probabilities"""
    assert source.count(before_frames) == source.count(before_probabilities) == 1
    instrumented = directory / "abc_instrumented.f"
    instrumented.write_text(source.replace(before_frames, dump_logD).replace(before_probabilities, dump_S))
    executable = directory / "abc_reference"
    lapack = ["-framework", "Accelerate"] if sys.platform == "darwin" else ["-llapack", "-lblas"]
    subprocess.run(
        [
            "gfortran",
            "-std=legacy",
            "-ffixed-line-length-none",
            "-O2",
            str(instrumented),
            str(ABC_DIR / "fun.f"),
            str(ABC_DIR / "lin.f"),
            str(EXAMPLE / "bkmp2.f"),
            str(EXAMPLE / "abc_bkmp2_adapter.f90"),
            "-o",
            str(executable),
            *lapack,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    yield TotalPES(potential), executable
    shutil.rmtree(directory)


@pytest.mark.parametrize("Jtot,jmax", [(0, 0), (1, 2)])
def test_direct_H3_flow_matches_dense_flow_and_abc_full_S(
    fortran_reference, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property, Jtot: int, jmax: int
) -> None:
    pes, executable = fortran_reference
    input_text = f"""&input
mass=1,1,1, jtot={Jtot}, ipar={(-1) ** Jtot}, jpar=1, jmax={jmax}, kmax={Jtot},
rmax=12, mtr=120, emax=0.6, enrg=0.45, dnrg=0, nnrg=1, nout=0, jout=0
/
"""
    subprocess.run([str(executable)], input=input_text, cwd=tmp_path, check=True, capture_output=True, text=True)
    abc_logD = np.loadtxt(tmp_path / "fort.97", skiprows=1).T
    values = np.loadtxt(tmp_path / "fort.98", skiprows=1)
    abc_S = (values[:, 0::2] + 1j * values[:, 1::2]).T

    mass = (1.007825 * 27.2114 / 0.014927625,) * 3
    diatom = build_delves_diatom_basis(asymptotic_potential(pes, mass), mass, jmax=jmax, E_max=0.6 / 27.2114)
    basis = build_delves_channels(diatom, Jtot=Jtot, system_parity=(-1) ** Jtot, exchange_parity=1, K_cut=Jtot)
    hamiltonian = DelvesHamiltonian(basis, pes)
    grid = build_radial_sectors((basis.rho_min, 12.0), ((12.0 - basis.rho_min) / 240.0,))
    import pyticc.matrix.delves.overlap as overlap_module
    import pyticc.matrix.delves.surface as surface_module

    def reject_primitive(*args, **kwargs):
        raise AssertionError("production flow attempted primitive assembly")

    original_overlap = overlap_module.get_sector_overlap_delves

    def require_contracted_overlap(*args, **kwargs):
        assert kwargs.get("coefficients_a") is not None
        assert kwargs.get("coefficients_b") is not None
        return original_overlap(*args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(surface_module, "_get_Hmat_delves_grid", reject_primitive)
        guard.setattr(overlap_module, "get_sector_overlap_delves", require_contracted_overlap)
        actual = solve(hamiltonian, [0.45 / 27.2114], grid, Propagation(device="cpu"))

    def dense_surface(self: DelvesHamiltonian, rho: float) -> DelvesSurface:
        H, S = get_surface_matrices_delves(self.basis, self.total_potential, rho)
        B, _ = get_delves_reference_basis(self.basis, self.total_potential, rho, asymptotic=False)
        energies, D, sigma = solve_surface_delves(B.T @ H @ B, B.T @ S @ B)
        return DelvesSurface(rho, energies, B @ D, sigma)

    monkeypatch.setattr(DelvesHamiltonian, "surface", dense_surface)
    dense = solve(hamiltonian, [0.45 / 27.2114], grid, Propagation(device="cpu"))

    np.testing.assert_allclose(actual.Y_asymptotic[0], dense.Y_asymptotic[0], rtol=2e-9, atol=2e-9)
    np.testing.assert_allclose(actual.Smat[0], dense.Smat[0], rtol=2e-9, atol=2e-9)
    np.testing.assert_allclose(actual.Y_asymptotic[0], abc_logD, rtol=2e-9, atol=2e-9)
    np.testing.assert_allclose(actual.Smat[0], abc_S, rtol=2e-9, atol=2e-9)
    np.testing.assert_allclose(actual.Smat[0].conj().T @ actual.Smat[0], np.eye(abc_S.shape[0]), atol=2e-12)
    record_property("max_logD_dense_error", float(np.max(abs(actual.Y_asymptotic[0] - dense.Y_asymptotic[0]))))
    record_property("max_S_dense_error", float(np.max(abs(actual.Smat[0] - dense.Smat[0]))))
    record_property("max_logD_ABC_error", float(np.max(abs(actual.Y_asymptotic[0] - abc_logD))))
    record_property("max_S_ABC_error", float(np.max(abs(actual.Smat[0] - abc_S))))
    shutil.rmtree(tmp_path)
