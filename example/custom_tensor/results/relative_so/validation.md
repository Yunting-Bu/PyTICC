# Tensor plugin validation

The generated Python kernel matched the interpreted expansion on 2 test blocks in `AtomDiatom_FS`.

The maximum absolute difference was **0 Hartree**.

## Checks

All matrices were finite, real and symmetric. Selected channel subblocks also matched in reverse order.

Explicit sums over Clebsch–Gordan coefficients verified the 6j scalar product rule for five sets of angular momenta spanning ranks one and two.

Subblocks were checked on the JAX CPU backend. GPU execution was not tested separately.

## Scope

The tests use sample parameters and synthetic radial data. Both implementations share elementary matrix elements. Agreement alone cannot establish every recoupling identity or validate physical parameters.
