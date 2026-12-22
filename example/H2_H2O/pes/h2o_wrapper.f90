subroutine pyticc_total_grid(bonds, V, n_grid)
    implicit none

    integer, intent(in) :: n_grid
    real(8), intent(in) :: bonds(3, n_grid)
    real(8), intent(out) :: V(n_grid)

    integer :: grid_index
    real(8) :: cosine, r_oh1, r_oh2, r_hh

    do grid_index = 1, n_grid
        r_oh1 = bonds(1, grid_index)
        r_oh2 = bonds(2, grid_index)
        r_hh = bonds(3, grid_index)
        cosine = (r_oh1**2 + r_oh2**2 - r_hh**2) / (2.0d0 * r_oh1 * r_oh2)
        cosine = max(-1.0d0, min(1.0d0, cosine))
        call H2OPotential(V(grid_index), r_oh1, r_oh2, cosine)
    end do
end subroutine pyticc_total_grid
