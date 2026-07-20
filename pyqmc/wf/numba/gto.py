
import numpy as np
import scipy.special
from numba import njit, jit
import pyqmc.wf.numba.spherical_harmonics as hsh
import pyqmc.configurations.distance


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


@njit(fastmath=True)
def mol_eval_gto(all_rvec, basis_ls, basis_arrays, max_l, splits, l_splits):
    pass

@njit(fastmath=True)
def mol_eval_gto_grad(all_rvec, basis_ls, basis_arrays, max_l, splits, l_splits):
    pass


@njit(fastmath=True)
def mol_eval_gto_lap(all_rvec, basis_ls, basis_arrays, max_l, splits, l_splits):
    pass


@njit("float64[:](float64[:], float64[:, :], float64[:])", fastmath=True)
def radial_gto(r2, coeffs, out):
    pass


@njit("float64[:, :](float64[:], float64[:, :], float64[:, :], float64[:, :])", fastmath=True)
def radial_gto_grad(r2, rvec, coeffs, out):
    pass

@njit("float64[:, :](float64[:], float64[:, :], float64[:, :], float64[:, :])", fastmath=True)
def radial_gto_lap(r2, rvec, coeffs, out):
    pass

 
@njit("float64(float64, float64[:, :])", fastmath=True)
def single_radial_gto(r2, coeffs):
    pass


@njit("float64[:](float64, float64[:], float64[:, :], float64[:])", fastmath=True)
def single_radial_gto_grad(r2, rvec, coeffs, out):
    pass


@njit("float64[:](float64, float64[:], float64[:, :], float64[:])", fastmath=True)
def single_radial_gto_lap(r2, rvec, coeffs, out):
    pass

 
def normalize_basis_coeffs(basis):
    pass
            

@njit(cache=True)
def mol_cutoffs(basis_ls, basis_arrays, splits, l_splits, expcutoff=20):
    pass


class AtomicOrbitalEvaluator:
    def __init__(self, mol, expcutoff=15):
        self.atom_coords = mol.atom_coords()
        natom = len(self.atom_coords)
        self.atom_names = [mol.atom_pure_symbol(i) for i in range(natom)]
        list2arr = lambda v: [[x[0], np.array(x[1:])] for x in v]

        basis_ls = {}
        basis_arrays = {}
        _splits = {}
        self.basis_coeffs = {}
        for k, v in mol._basis.items():
            array_basis = list2arr(v)# for k, v in mol._basis.items()}
            ls, bases = list(zip(*array_basis))
            basis_ls[k] = np.asarray(ls)
            basis_coeffs = normalize_basis_coeffs(array_basis)
            self.basis_coeffs[k]=basis_coeffs
            for bas, norm in zip(bases, basis_coeffs):
                bas[:, 1] = norm
            _splits[k] = np.array([len(b) for b in bases])
            basis_arrays[k] = np.concatenate(bases, axis=0)
        max_l = {k: np.amax(zip(*v).__next__()) for k, v in mol._basis.items()}

        
        self.basis_ls = np.concatenate([basis_ls[atom] for atom in self.atom_names])
        self.basis_arrays = np.concatenate([basis_arrays[atom] for atom in self.atom_names])
        splits = np.concatenate([[0]] + [_splits[atom] for atom in self.atom_names])
        self.splits = np.cumsum(splits)
        self.max_l = np.asarray([max_l[atom] for atom in self.atom_names])
        self.l_splits = np.cumsum([0] + [len(basis_ls[atom]) for atom in self.atom_names])

        self.dtype = float

        self.dist = pyqmc.configurations.distance.RawDistance()
        self.gto_func = dict(
            GTOval_sph=mol_eval_gto,
            GTOval_sph_deriv1=mol_eval_gto_grad,
            GTOval_sph_deriv2=mol_eval_gto_lap,
        )

        self.atom_cutoff, self.l_cutoff = mol_cutoffs(
            self.basis_ls, 
            self.basis_arrays, 
            self.splits, 
            self.l_splits, 
            expcutoff=expcutoff,
        )

    def eval_gto(self, eval_str, configs):
        """
        configs is (n, 3)
        """
        rvec = self.dist.pairwise(self.atom_coords[np.newaxis], configs[np.newaxis])[0]
        return self.gto_func[eval_str](
            rvec,
            self.basis_ls, 
            self.basis_arrays,
            self.max_l,
            self.splits,
            self.l_splits,
        )
