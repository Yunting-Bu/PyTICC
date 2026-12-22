# Tensor plugin validation

The generated Python kernel matched the interpreted expansion on 4 test blocks in `HundCaseA`.

The maximum absolute difference was **0 Hartree**.

## Checks

All matrices were finite, real and symmetric. Selected channel subblocks also matched in reverse order.

Subblocks were checked on the JAX CPU backend. GPU execution was not tested separately.

The signed basis matrices conserved inversion parity.

## Scope

The tests use sample parameters and synthetic radial data. Both implementations share elementary matrix elements. Agreement alone cannot establish every recoupling identity or validate physical parameters.
