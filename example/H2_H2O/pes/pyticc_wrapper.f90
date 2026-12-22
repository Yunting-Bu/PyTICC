subroutine pyticc_cartesian_interaction_grid(cartesian, V, n_atom, n_grid)
    use paraspl, only: dir
    use variates_for_calculation, only: judisp, symmetryA, symmetryB
    implicit none

    integer, intent(in) :: n_atom
    integer, intent(in) :: n_grid
    real(8), intent(in) :: cartesian(n_atom, 3, n_grid)
    real(8), intent(out) :: V(n_grid)

    integer :: atom_1, atom_2, grid_index, pair_index
    real(8) :: Cts(3, 5), Jcb(9), delta(3), xbond(10)
    real(8) :: switch_value, V_long, multipole_coordinates(4)
    real(8), allocatable :: pip(:,:), V_a(:), V_b(:), V_short(:)
    logical :: multipole_ready
    character(100), parameter :: short_range_dir = './PES/h2oh2_shortrange_Yu/'

    if (n_atom /= 5) stop 'H2O-H2 Cartesian PES requires five atoms'
    if (n_grid == 0) return

    allocate(pip(101, n_grid), V_a(n_grid), V_b(n_grid), V_short(n_grid))
    do grid_index = 1, n_grid
        pair_index = 0
        do atom_1 = 1, 4
            do atom_2 = atom_1 + 1, 5
                pair_index = pair_index + 1
                delta = cartesian(atom_2, :, grid_index) - cartesian(atom_1, :, grid_index)
                xbond(pair_index) = exp(-sqrt(dot_product(delta, delta)) / 4.0d0)
            end do
        end do
        call bemsav(xbond, pip(:, grid_index))
    end do
    call nnfit_1(101, n_grid, pip, V_a, 0, short_range_dir, 1)
    call nnfit_2(101, n_grid, pip, V_b, 0, short_range_dir, 1)
    V_short = 0.5d0 * (V_a + V_b)

    Cts = transpose(cartesian(:, :, 1))
    call CtsToJcb_5atoms(Cts, Jcb)
    switch_value = 1.0d0 / (1.0d0 + exp(-1.4d0 * (Jcb(5) - 16.0d0)))
    if (Jcb(5) <= 14.0d0 .and. switch_value <= 1.0d-3) then
        V = V_short
        deallocate(pip, V_a, V_b, V_short)
        return
    end if

    dir = './PES/h2oh2_longrange_Yu/'
    call read_mult_polar_disp_val
    symmetryA = 5
    symmetryB = 2
    judisp = 0
    multipole_ready = .false.
    do grid_index = 1, n_grid
        Cts = transpose(cartesian(:, :, grid_index))
        call CtsToJcb_5atoms(Cts, Jcb)
        if (.not. multipole_ready) then
            multipole_coordinates = Jcb(1:4)
            call get_mult_polar_disp(Jcb(1), Jcb(2), Jcb(3), Jcb(4))
            multipole_ready = .true.
        else if (maxval(abs(Jcb(1:4) - multipole_coordinates)) > 1.0d-10) then
            multipole_coordinates = Jcb(1:4)
            call get_mult_polar_disp(Jcb(1), Jcb(2), Jcb(3), Jcb(4))
        end if
        call long_range_interaction(Jcb(5), 0.0d0, Jcb(6), Jcb(7), Jcb(9), Jcb(8), 0.0d0, V_long)
        switch_value = 1.0d0 / (1.0d0 + exp(-1.4d0 * (Jcb(5) - 16.0d0)))
        V(grid_index) = (1.0d0 - switch_value) * V_short(grid_index) + switch_value * V_long
    end do
    deallocate(pip, V_a, V_b, V_short)
end subroutine pyticc_cartesian_interaction_grid


subroutine omp_set_num_threads(thread_count)
    implicit none

    integer, intent(in) :: thread_count
end subroutine omp_set_num_threads
