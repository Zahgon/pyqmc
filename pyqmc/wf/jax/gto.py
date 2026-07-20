import jax
import jax.numpy as jnp
import logging
from functools import partial
from typing import Generator
import itertools
import numpy as np

log = logging.getLogger()


def angular_momentum_xyz(ell: int) -> Generator[tuple[int, int, int], None, None]:
    pass


def _cartesian_gto(
    centers: jax.Array,
    ijk: jax.Array,
    expts: jax.Array,
    coeffs: jax.Array,
    images: jax.Array,
    xyz: jax.Array,
) -> jax.Array:
    pass


def _cartesian_gto_grad(
    centers: jax.Array,
    ijk: jax.Array,
    expts: jax.Array,
    coeffs: jax.Array,
    images: jax.Array,
    xyz: jax.Array,
) -> jax.Array:
    pass


def _cartesian_gto_vgl(
    centers: jax.Array,
    ijk: jax.Array,
    expts: jax.Array,
    coeffs: jax.Array,
    images: jax.Array,
    xyz: jax.Array,
) -> jax.Array:
    pass


def create_gto_evaluator(mol, nimages=1):
    pass


def test_laplacian():
    pass


def test_pbc():
    pass


if __name__ == "__main__":
    test_laplacian()
    test_pbc()
