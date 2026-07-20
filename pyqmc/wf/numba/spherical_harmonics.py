
from numba import njit

SPHERICART_LMAX_HARDCODED = 6


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_L0(
    sph_i,
):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_DERIVATIVE_L0(
    sph_i,
    dx_sph_i,
    dy_sph_i,
    dz_sph_i,
):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_L1( x, y, z, sph_i,):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_DERIVATIVE_L1( sph_i, dx_sph_i, dy_sph_i, dz_sph_i,):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_L2( x, y, z, x2, y2, z2, sph_i,):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_DERIVATIVE_L2(
    x, y, z, x2, y2, z2, sph_i, dx_sph_i, dy_sph_i, dz_sph_i,
):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_L3( x, y, z, x2, y2, z2, sph_i,):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_DERIVATIVE_L3(
    x, y, z, x2, y2, z2, sph_i, dx_sph_i, dy_sph_i, dz_sph_i,
):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_L4( x, y, z, x2, y2, z2, sph_i,):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_DERIVATIVE_L4(
    x, y, z, x2, y2, z2, sph_i, dx_sph_i, dy_sph_i, dz_sph_i,
):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_L5( x, y, z, x2, y2, z2, sph_i,):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_DERIVATIVE_L5(
    x, y, z, x2, y2, z2, sph_i, dx_sph_i, dy_sph_i, dz_sph_i,
):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_L6( x, y, z, x2, y2, z2, sph_i,):
    pass


@njit(fastmath=True, cache=True)
def COMPUTE_SPH_DERIVATIVE_L6(
    x, y, z, x2, y2, z2, sph_i, dx_sph_i, dy_sph_i, dz_sph_i,
):
    pass


"""
Combines the macro hard-coded Ylm calculators to get all the terms up to a
given value. Macro version. This uses if  to decide at compile time
which macro(s) should be called
"""

@njit(fastmath=True, cache=True)
def SPH0(x, y, z, x2, y2, z2, sph_i,):
    pass

@njit(fastmath=True, cache=True)
def SPH1(x, y, z, x2, y2, z2, sph_i,):
    pass

@njit(fastmath=True, cache=True)
def SPH2(x, y, z, x2, y2, z2, sph_i,):
    pass

@njit(fastmath=True, cache=True)
def SPH3(x, y, z, x2, y2, z2, sph_i,):
    pass

@njit(fastmath=True, cache=True)
def SPH4(x, y, z, x2, y2, z2, sph_i,):
    pass

@njit(fastmath=True, cache=True)
def SPH5(x, y, z, x2, y2, z2, sph_i,):
    pass

@njit(fastmath=True, cache=True)
def SPH6(x, y, z, x2, y2, z2, sph_i,):
    pass

@njit(fastmath=True, cache=True)
def SPH0_GRAD(x, y, z, x2, y2, z2, sph_i, dsdx, dsdy, dsdz):
    pass

@njit(fastmath=True, cache=True)
def SPH1_GRAD(x, y, z, x2, y2, z2, sph_i, dsdx, dsdy, dsdz):
    pass

@njit(fastmath=True, cache=True)
def SPH2_GRAD(x, y, z, x2, y2, z2, sph_i, dsdx, dsdy, dsdz):
    pass

@njit(fastmath=True, cache=True)
def SPH3_GRAD(x, y, z, x2, y2, z2, sph_i, dsdx, dsdy, dsdz):
    pass

@njit(fastmath=True, cache=True)
def SPH4_GRAD(x, y, z, x2, y2, z2, sph_i, dsdx, dsdy, dsdz):
    pass

@njit(fastmath=True, cache=True)
def SPH5_GRAD(x, y, z, x2, y2, z2, sph_i, dsdx, dsdy, dsdz):
    pass

@njit(fastmath=True, cache=True)
def SPH6_GRAD(x, y, z, x2, y2, z2, sph_i, dsdx, dsdy, dsdz):
    pass


@njit(fastmath=True, cache=True)
def HARDCODED_SPH_MACRO( HARDCODED_LMAX, x, y, z, x2, y2, z2, sph_i,):
    pass


@njit(fastmath=True, cache=True)
def HARDCODED_SPH_DERIVATIVE_MACRO(
    HARDCODED_LMAX, x, y, z, x2, y2, z2, sph_i, dx_sph_i, dy_sph_i, dz_sph_i,
):
    pass

