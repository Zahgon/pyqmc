
import numpy as np
import scipy.special
from numba import njit
import pyqmc.wf.numba.spherical_harmonics as hsh
import pyqmc.wf.numba.gto as gto
import pyscf.pbc.gto.cell
import pyqmc.wf.orbitals as pyqorb
import pyqmc.configurations.distance


"""
Wrappers for hsh.SPHn: evaluate spherical harmonics through l=2
v: (3,) vector to evaluate
out: ((n+1)**2,) output array
"""
@njit(cache=True, fastmath=True)
def sph0(v, out):
    pass

@njit(cache=True, fastmath=True)
def sph1(v, out):
    pass

@njit(cache=True, fastmath=True)
def sph2(v, out):
    pass

@njit(cache=True, fastmath=True)
def sph3(v, out):
    pass

@njit(cache=True, fastmath=True)
def sph4(v, out):
    pass

@njit(cache=True, fastmath=True)
def sph5(v, out):
    pass

@njit(cache=True, fastmath=True)
def sph0_grad(v, out):
    pass

@njit(cache=True, fastmath=True)
def sph1_grad(v, out):
    pass

@njit(cache=True, fastmath=True)
def sph2_grad(v, out):
    pass

@njit(cache=True, fastmath=True)
def sph3_grad(v, out):
    pass

@njit(cache=True, fastmath=True)
def sph4_grad(v, out):
    pass

@njit(cache=True, fastmath=True)
def sph5_grad(v, out):
    pass


@njit(fastmath=True, cache=False)
def _pbc_eval_gto(all_rvec, basis_ls, basis_arrays, max_l, splits, l_splits, Ls, num_Ls, r2_l_cutoff, r2_cutoff, phases):
    pass


@njit(fastmath=True, cache=False)
def _single_atom(ao, rvec, basis_ls_a, basis_a, l_split_a, Ls_a, r2_l_cutoff, cut, astart, max_l, phases):
    pass


@njit(fastmath=True, cache=False)
def _pbc_eval_gto_grad(all_rvec, basis_ls, basis_arrays, max_l, splits, l_splits, Ls, num_Ls, r2_l_cutoff, r2_cutoff, phases):
    pass


@njit(fastmath=True, cache=False)
def _single_atom_grad(ao, rvec, basis_ls_a, basis_a, l_split_a, Ls_a, r2_l_cutoff, cut, astart, max_l, phases):
    pass


@njit(fastmath=True, cache=False)
def _pbc_eval_gto_lap(all_rvec, basis_ls, basis_arrays, max_l, splits, l_splits, Ls, num_Ls, r2_l_cutoff, r2_cutoff, phases):
    pass


@njit(fastmath=True, cache=False)
def _single_atom_lap(ao, rvec, basis_ls_a, basis_a, l_split_a, Ls_a, r2_l_cutoff, cut, astart, max_l, phases):
    pass


@njit(cache=True)
def max_distance_in_cell(lvecs):
    pass


@njit(cache=True)
def calc_num_Ls(rvec, Ls, basis_arrays, basis_ls, splits, l_splits, expcutoff):
    pass


@njit(cache=True)
def max_Ls(Ls, lvecs, basis_ls, basis_arrays, splits, l_splits, expcutoff=20):
    pass


class PeriodicAtomicOrbitalEvaluator(gto.AtomicOrbitalEvaluator):
    def __init__(self, cell, kpts=None, eval_gto_precision=None):
        super().__init__(cell)
        if kpts is None: kpts = np.zeros((1, 3))
        self.kpts = kpts
        eval_gto_precision = 1e-2 if eval_gto_precision is None else eval_gto_precision
        self.rcut = _estimate_rcut(cell, eval_gto_precision)#.max()
        Ls = cell.get_lattice_Ls(rcut=self.rcut.max(), dimension=3)
        self.Ls = Ls[np.argsort(np.linalg.norm(Ls, axis=1))]
        expcutoff = -3.5*np.log(eval_gto_precision) # this number is a guess
        self.num_Ls, self.atom_cutoff, self.l_cutoff = max_Ls(
            self.Ls, 
            cell.lattice_vectors(), 
            self.basis_ls, 
            self.basis_arrays, 
            self.splits, 
            self.l_splits, 
            expcutoff=expcutoff,
        )
        self.Lmax = self.num_Ls.max()

        phases = np.exp(1j * self.Ls @ kpts.T)
        self.phases = np.real_if_close(phases)
        self.dtype =  self.phases.dtype
        self.get_wrapphase = pyqorb.get_wrapphase_complex if self.dtype == complex else pyqorb.get_wrapphase_real

        self.dist = pyqmc.configurations.distance.RawDistance() # don't use minimal image
        self._gto_func = dict(
            GTOval_sph=_pbc_eval_gto,
            GTOval_sph_deriv1=_pbc_eval_gto_grad,
            GTOval_sph_deriv2=_pbc_eval_gto_lap,
        )


    def eval_gto(self, eval_str, configs):
        eval_str = eval_str.replace("PBC", "")
        rvec = self.dist.pairwise(self.atom_coords[np.newaxis], configs[np.newaxis])[0]
        return self._gto_func[eval_str](
            rvec,
            self.basis_ls, 
            self.basis_arrays,
            self.max_l,
            self.splits,
            self.l_splits,
            self.Ls[:self.Lmax],
            self.num_Ls,
            self.l_cutoff,
            self.atom_cutoff,
            self.phases,
        )
        



def _estimate_rcut(cell, eval_gto_precision):
    pass
