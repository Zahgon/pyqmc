
import numpy as np
import pyqmc.method.mc as mc
import pyqmc.observables.obdm as obdm
import pyqmc.gpu as gpu
import pyqmc.wf.orbitals
import pyqmc.pbc.supercell as supercell
import warnings


class TBDMAccumulator:

    def __init__(
        self,
        mol,
        orb_coeff,
        spin,
        nsweeps=4,
        tstep=0.50,
        warmup=200,
        naux=None,
        ijkl=None,
        kpts=None,
        eval_gto_precision=None,
    ):
        self._mol = mol
        self._tstep = tstep
        self._nsweeps = nsweeps
        self._spin = spin
        self._naux = naux
        self._warmup = warmup

        if kpts is None:
            self.orbitals = pyqmc.wf.orbitals.MoleculeOrbitalEvaluator(mol, orb_coeff)
            norb_up = orb_coeff[0].shape[1]
            norb_down = orb_coeff[1].shape[1]
            if hasattr(mol, "a"):
                warnings.warn(
                    "Using molecular orbital evaluator for a periodic system. This is likely wrong unless you know what you're doing. Make sure to pass kpts into TBDM if you want to use the periodic orbital evaluator."
                )
        else:
            if not hasattr(mol, "original_cell"):
                mol = supercell.get_supercell(mol, np.eye(3))
            self.orbitals = pyqmc.wf.orbitals.PBCOrbitalEvaluatorKpoints(
                mol, orb_coeff, kpts, eval_gto_precision=eval_gto_precision
            )
            norb_up = np.sum([o.shape[1] for o in orb_coeff[0]])
            norb_down = np.sum([o.shape[1] for o in orb_coeff[1]])

        self.dtype = self.orbitals.mo_dtype
        self._spin_sector = spin
        self._electrons = [
            np.arange(spin[s] * mol.nelec[0], mol.nelec[0] + spin[s] * mol.nelec[1])
            for s in [0, 1]
        ]

        if ijkl is None:
            ijkl = [
                [i, j, k, l]
                for i in range(norb_up)
                for j in range(norb_up)
                for k in range(norb_down)
                for l in range(norb_down)
            ]
        self._ijkl = np.array(ijkl).T
        self._warmed_up = False

    def warm_up(self, naux):
        pass

    def get_configurations(self, nconf):
        pass

    def __call__(self, configs, wf):
        """Gathers quantities from equation (10) of DOI:10.1063/1.4793531.

        assignments maps from the auxilliary walkers onto the main walkers.
        It should be of length [nsweeps,nconf], and contain integers between 0 and naux.
        """

        nconf, nelec = configs.configs.shape[:2]
        if not self._warmed_up:
            naux = nconf if self._naux is None else self._naux
            self.warm_up(naux)
            self._warmed_up = True

        aux = self.get_configurations(nconf)

        ao_configs = self.orbitals.aos("GTOval_sph", configs)
        ao_configs = ao_configs.reshape(
            (ao_configs.shape[0], nconf, -1, ao_configs.shape[-1])
        )
        orb_configs = [
            self.orbitals.mos(ao_configs[..., self._electrons[spin], :], spin)
            for spin in [0, 1]
        ]
        results = {
            "value": np.zeros((nconf, self._ijkl.shape[1]), dtype=self.dtype),
            "norm_a": np.zeros((nconf, orb_configs[0].shape[-1])),
            "norm_b": np.zeros((nconf, orb_configs[1].shape[-1])),
        }
        orb_configs = [orb_configs[s][:, :, self._ijkl[2 * s]] for s in [0, 1]]

        down_start = [np.min(self._electrons[s]) for s in [0, 1]]

        _, saved0 = list(
            zip(*[wf.testvalue(e, configs.electron(e)) for e in range(nelec)])
        )
        for sweep in range(self._nsweeps):
            fsum = [
                gpu.cp.sum(gpu.cp.abs(aux["orbs"][spin][sweep]) ** 2, axis=1)
                for spin in [0, 1]
            ]
            norm = [
                gpu.cp.abs(aux["orbs"][spin][sweep]) ** 2 / fsum[spin][:, np.newaxis]
                for spin in [0, 1]
            ]

            wfratio = []
            electrons_a_ind = []
            electrons_b_ind = []
            for ea in self._electrons[0]:
                electrons_b = self._electrons[1][self._electrons[1] != ea]
                epos_a = aux["configs"][0][sweep].electron(0)
                epos_b = aux["configs"][1][sweep].electron(0)
                wfratio_a, saved_a = wf.testvalue(ea, epos_a)
                wf.updateinternals(ea, epos_a, configs, saved_values=saved_a)
                wfratio_b = wf.testvalue_many(electrons_b, epos_b)
                wf.updateinternals(
                    ea, configs.electron(ea), configs, saved_values=saved0[ea]
                )
                wfratio.append(wfratio_a[:, np.newaxis] * wfratio_b)
                electrons_a_ind.extend([ea - down_start[0]] * len(electrons_b))
                electrons_b_ind.extend(electrons_b - down_start[1])
            wfratio = np.concatenate(wfratio, axis=1)

            """
            orbratio collects 
            phi_i(r1) phi_j(r1') phi_k(r2) phi_l(r2')/rho(r1') rho(r2')
            """
            phi_j_r1p = aux["orbs"][0][sweep][..., self._ijkl[1]]
            phi_l_r2p = aux["orbs"][1][sweep][..., self._ijkl[3]]
            rho1rho2 = 1.0 / (fsum[0] * fsum[1])
            orbratio = gpu.cp.einsum(
                "nio,nio,no,no,n ->nio",
                orb_configs[0][:, electrons_a_ind, :],  # phi_i(r1)
                orb_configs[1][:, electrons_b_ind, :],  # phi_k(r2)
                phi_j_r1p.conj(),  # phi_j^*(r1)
                phi_l_r2p.conj(),  # phi_l^*(r2)
                rho1rho2,
            )

            results["value"] += gpu.asnumpy(
                gpu.cp.einsum("in,inj->ij", wfratio, orbratio)
            )
            results["norm_a"] += gpu.asnumpy(norm[0])
            results["norm_b"] += gpu.asnumpy(norm[1])

        results["value"] /= self._nsweeps
        for e in ["a", "b"]:
            results["norm_%s" % e] /= self._nsweeps

        return results

    def keys(self):
        return set(["value", "norm_a", "norm_b"])

    def shapes(self):
        d = {
            "value": (self._ijkl.shape[1],),
        }
        nmo = self.orbitals.nmo()
        for e, s in zip(["a", "b"], self._spin_sector):
            d["norm_%s" % e] = (nmo[s],)
        return d

    def avg(self, configs, wf):
        return {k: np.mean(it, axis=0) for k, it in self(configs, wf).items()}


def normalize_tbdm(tbdm, norm_a, norm_b):
    """Returns tbdm by taking the ratio of the averages in Eq. (10) of DOI:10.1063/1.4793531."""
    return tbdm / np.einsum("i,j,k,l->ijkl", norm_a, norm_a, norm_b, norm_b) ** 0.5
