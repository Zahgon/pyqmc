
import numpy as np
import pyqmc.gpu as gpu
import pyscf.pbc.gto.eval_gto
import pyscf.pbc.gto.cell
import pyqmc.configurations.distance
import pyqmc.configurations.coord
import functools

"""
The evaluators have the concept of a 'set' of atomic orbitals, that may apply to 
different sets of molecular orbitals

For example, for the PBC evaluator, each k-point is a set, since each molecular 
orbital is only a sum over the k-point of its type.

In the future, this could apply to orbitals of a given point group symmetry, for example.
"""


def get_wrapphase_real(x):
    pass


def get_wrapphase_complex(x):
    pass


def get_complex_phase(x):
    pass


def mol_eval_gto(mol, evalstr, primcoords):
    pass


class MoleculeOrbitalEvaluator:
    def __init__(self, mol, mo_coeff, evaluate_orbitals_with="pyscf"):
        self.parameters = {
            "mo_coeff_alpha": gpu.cp.asarray(mo_coeff[0]),
            "mo_coeff_beta": gpu.cp.asarray(mo_coeff[1]),
        }
        self.parm_names = ["mo_coeff_alpha", "mo_coeff_beta"]
        iscomplex = bool(sum(map(gpu.cp.iscomplexobj, self.parameters.values())))

        self._mol = mol
        self.ao_dtype = float # evaluator.dtype
        self.mo_dtype = complex if iscomplex else self.ao_dtype
        if evaluate_orbitals_with == "pyscf":
            self.eval_gto = functools.partial(mol_eval_gto, self._mol)
        elif evaluate_orbitals_with == "numba":
            import pyqmc.wf.numba.gto
            evaluator = pyqmc.wf.numba.gto.AtomicOrbitalEvaluator(mol)

            self.eval_gto = evaluator.eval_gto
        else:
            raise ValueError(f"{evaluate_orbitals_with} not recognized; evaluate_orbitals_with must be 'pyscf' or 'numba'")

    def nmo(self):
        return [
            self.parameters["mo_coeff_alpha"].shape[-1],
            self.parameters["mo_coeff_beta"].shape[-1],
        ]

    def aos(self, eval_str, configs, mask=None):
        """"""
        mycoords = configs.configs if mask is None else configs.configs[mask]
        mycoords = mycoords.reshape((-1, mycoords.shape[-1]))
        aos = gpu.cp.asarray(self.eval_gto(eval_str, mycoords))[np.newaxis]
        if len(aos.shape) == 4:  # if derivatives are included
            return aos.reshape((1, aos.shape[1], *mycoords.shape[:-1], aos.shape[-1]))
        else:
            return aos.reshape((1, *mycoords.shape[:-1], aos.shape[-1]))

    def mos(self, ao, spin):
        return ao[0].dot(self.parameters[self.parm_names[spin]])

    def pgradient(self, ao, spin):
        nelec = [self.parameters[self.parm_names[spin]].shape[1]]
        return (gpu.cp.array(nelec), ao)



def cell_eval_gto(orb_evaluator, evalstr, primcoords):
    pass


class PBCOrbitalEvaluatorKpoints:

    def __init__(self, cell, mo_coeff=None, kpts=None, eval_gto_precision=None, evaluate_orbitals_with="pyscf"):
        """
        :parameter cell: PyQMC supercell object (from get_supercell)
        :parameter mo_coeff: (2, nk, nao, nelec) array. MO coefficients for all kpts of primitive cell. If None, this object can't evaluate mos(), but can still evaluate aos().
        :parameter kpts: list of kpts to evaluate AOs
        :eval_gto_precision: desired value of orbital at rcut, used for determining rcut for periodic system. Default value = 0.01
        """
        self._cell = cell.original_cell
        self.S = cell.S
        self.Lprim = self._cell.lattice_vectors()

        self._kpts = np.zeros((1, 3)) if kpts is None else np.asarray(kpts).reshape((-1, 3))
        self.isgamma = np.abs(self._kpts).sum() < 1e-9

        eval_gto_precision = 1e-2 if eval_gto_precision is None else eval_gto_precision

        if mo_coeff is not None:
            nelec_per_kpt = [np.asarray([m.shape[1] for m in mo]) for mo in mo_coeff]
            self.param_split = [np.cumsum(nelec_per_kpt[spin]) for spin in [0, 1]]
            self.parm_names = ["mo_coeff_alpha", "mo_coeff_beta"]
            self.parameters = {
                "mo_coeff_alpha": gpu.cp.asarray(np.concatenate(mo_coeff[0], axis=1)),
                "mo_coeff_beta": gpu.cp.asarray(np.concatenate(mo_coeff[1], axis=1)),
            }
            iscomplex = bool(
                sum(map(gpu.cp.iscomplexobj, self.parameters.values()))
            )
        else:
            iscomplex = False

        self.mo_dtype = complex if iscomplex else float
        self.get_wrapphase = get_wrapphase_complex if iscomplex else get_wrapphase_real

        self.rcut = _estimate_rcut(self._cell, eval_gto_precision)
        Ls = self._cell.get_lattice_Ls(rcut=self.rcut.max(), dimension=3)
        self.Ls = Ls[np.argsort(np.linalg.norm(Ls, axis=1))]
        if evaluate_orbitals_with == "pyscf":
            self.eval_gto = functools.partial(cell_eval_gto, self)
        elif evaluate_orbitals_with == "numba":
            import pyqmc.wf.numba.pbcgto
            evaluator = pyqmc.wf.numba.pbcgto.PeriodicAtomicOrbitalEvaluator(cell.original_cell, kpts=self._kpts, eval_gto_precision=eval_gto_precision)
            self.eval_gto = evaluator.eval_gto
        else:
            raise ValueError(f"{evaluate_orbitals_with} not recognized; evaluate_orbitals_with must be 'pyscf' or 'numba'")

    def nmo(self):
        return [
            self.parameters["mo_coeff_alpha"].shape[-1],
            self.parameters["mo_coeff_beta"].shape[-1],
        ]

    def aos(self, eval_str, configs, mask=None):
        """
        Returns an ndarray in order [k,..., orbital] of the ao's if value is requested

        if a derivative is requested, will instead return [k,d,...,orbital].

        The ... is the total length of mycoords. You'll need to reshape if you want the original shape
        """
        mycoords = configs.configs if mask is None else configs.configs[mask]
        mycoords = mycoords.reshape((-1, mycoords.shape[-1]))
        primcoords, primwrap = pyqmc.pbc.pbc.enforce_pbc(self.Lprim, mycoords)
        ao = gpu.cp.asarray(self.eval_gto(eval_str, primcoords))
        if not self.isgamma:
            wrap = configs.wrap if mask is None else configs.wrap[mask]
            wrap = np.dot(wrap, self.S)
            wrap = wrap.reshape((-1, wrap.shape[-1])) + primwrap
            kdotR = np.linalg.multi_dot(
                (self._kpts, self._cell.lattice_vectors().T, wrap.T)
            )
            wrap_phase = self.get_wrapphase(kdotR)
            ao = gpu.cp.einsum("k...,k...a->k...a", wrap_phase, ao)
        if len(ao.shape) == 4:  # if derivatives are included
            return ao.reshape(
                (ao.shape[0], ao.shape[1], *mycoords.shape[:-1], ao.shape[-1])
            )
        else:
            return ao.reshape((ao.shape[0], *mycoords.shape[:-1], ao.shape[-1]))

    def mos(self, ao, spin):
        """ao should be [k,[d],...,ao].
        Returns a concatenated list of all molecular orbitals in form [..., mo]

        In the derivative case, returns [d,..., mo]
        """
        p = np.split(
            self.parameters[self.parm_names[spin]],
            self.param_split[spin],
            axis=-1,
        )
        ps = [0] + list(self.param_split[spin])
        nelec = self.parameters[self.parm_names[spin]].shape[1]
        out = gpu.cp.zeros([nelec, *ao[0].shape[:-1]], dtype=self.mo_dtype)
        for i, ak, mok in zip(range(len(ao)), ao, p[:-1]):
            gpu.cp.einsum(
                "...a,an->n...", ak, mok, out=out[ps[i] : ps[i + 1]], optimize="greedy"
            )
        return out.transpose([*np.arange(1, len(out.shape)), 0])

    def pgradient(self, ao, spin):
        """
        returns:
        N sets of atomic orbitals
        split: which molecular orbitals correspond to which set

        You can construct the determinant by doing, for example:
        split, aos = pgradient(self.aos)
        mos = np.split(range(nmo),split)
        for ao, mo in zip(aos,mos):
            for i in mo:
                pgrad[:,:,i] = self._testcol(i,spin,ao)

        """
        return self.param_split[spin], ao


def _estimate_rcut(cell, eval_gto_precision):
    pass
