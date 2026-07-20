
import numpy as np
import pyqmc.pbc.supercell
import pyqmc.pbc.pbc


def get_twist(cell, S, frac_twist):
    pass


def get_frac_twist(cell, S, twist):
    pass


def create_supercell_twists(supercell, mf, tol=12):
    """

    Args:
    supercell: a supercell object made from pyqmc.supercell.make_supercell
    mf: a mf object with KRKS
    tol: number of decimals to round the k-points. Default should be ok for most meshes

    Returns:
    dictionary:
       twists: a list of ks's
       counts: number of k-points in the primitive cell that correspond to the twist
       kinds: indices of the k-points that correspond to the twist
    """
    kpts = mf.kpts
    super_reciprocal_vectors = supercell.reciprocal_vectors()
    frac = kpts @ np.linalg.inv(super_reciprocal_vectors)
    frac = np.around(frac, tol) % 1
    super_kpts = frac @ super_reciprocal_vectors

    twists, indices, counts = np.unique(
        np.round(super_kpts, tol), axis=0, return_counts=True, return_inverse=True
    )
    kinds = []
    for i in range(twists.shape[0]):
        k = np.argwhere(indices == i)
        kinds.append(k[:, 0])

    return {"twists": twists, "counts": counts, "primitive_ks": kinds}
