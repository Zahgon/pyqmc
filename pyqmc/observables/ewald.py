
import numpy as np
import pyqmc
import pyqmc.observables.energy
import pyqmc.gpu as gpu


class Ewald:

    def __init__(self, cell, ewald_gmax=200, nlatvec=1):
        """
        :parameter cell: pyscf Cell object (simulation cell)
        :parameter int ewald_gmax: how far to take reciprocal sum; probably never needs to be changed.
        :parameter int nlatvec: how far to take real-space sum; probably never needs to be changed.
        """
        self.nelec = np.array(cell.nelec)
        self.atom_coords = cell.atom_coords()
        self.atom_charges = gpu.cp.asarray(cell.atom_charges())
        self.latvec = cell.lattice_vectors()
        self.set_lattice_displacements(nlatvec)
        self.set_up_reciprocal_ewald_sum(ewald_gmax)

    def set_lattice_displacements(self, nlatvec):
        pass

    def set_up_reciprocal_ewald_sum(self, ewald_gmax):
        pass

    def set_ewald_constants(self, cellvolume):
        pass


    def ee_const(self, ne):
        return ne * (ne - 1) / 2 * self.ijconst + ne * self.squareconst

    def ei_const(self, ne):
        return -ne * self.i_sum * self.ijconst

    def e_single(self, ne):
        pass

    def ewald_ion(self):
        pass

    def ewald_electron(self, configs):
        r"""
        Compute the Ewald sum for e-e and e-ion

        Note: We ignore the constant term :math:`\frac{N_e}{2} C_{\rm self\ image}` in the real-space e-e sum corresponding to the interaction of an electron with its own image in other cells.

        Real space e-e:

        .. math:: E_{\rm real\ space}^{ee} = \sum_{\vec{n}} \sum_{i<j}^{N_e} \frac{{\rm erfc}(\alpha r_{ijn})}{r_{ijn}}

        Real space e-i:

        .. math:: E_{\rm real\ space}^{e\text{-ion}} = {\sum_{\vec{n}}} \sum_{i=1}^{N_e} \sum_{I=1}^{N_{ion}} -Z_I \frac{{\rm erfc}(\alpha r_{iIn})}{r_{iIn}}

        Reciprocal space e-e:

        .. math:: E_{\rm reciprocal\ space}^{ee} = \sum_{\vec{G}>0} W_G \left| \sum_{i=1}^{N_e} e^{-i\vec{k}\cdot\vec{x}_i} \right|^2

        Reciprocal space e-i:

        .. math:: E_{\rm reciprocal\ space}^{e\text{-ion}} = \sum_{\vec{G}>0} W_G {\rm Re} \left[ 2 \sum_{i=1}^{N_e} \sum_{I=1}^{N_{ion}} -Z_I e^{-i\vec{k}\cdot\vec{x}_i} e^{i\vec{k}\cdot\vec{x}_I} \right]

        :parameter configs: electron positions (walkers)
        :type configs: (nconf, nelec, 3) PeriodicConfigs object
        :returns:
            * ee: electron-electron part
            * ei: electron-ion part
        :rtype: float, float
        """
        nconf, nelec, ndim = configs.configs.shape

        ei_distances = configs.dist.pairwise(
            self.atom_coords[np.newaxis], configs.configs
        )
        ei_cij = real_cij(ei_distances, self.lattice_displacements, self.alpha)
        ei_real_separated = gpu.cp.einsum("a,cae->ce", -self.atom_charges, ei_cij)

        ee_real_separated = gpu.cp.zeros((nconf, nelec))
        if nelec > 1:
            ee_distances, ee_inds = configs.dist.dist_matrix(configs.configs)
            ee_cij = real_cij(ee_distances, self.lattice_displacements, self.alpha)

            for (i, j), val in zip(ee_inds, ee_cij.T):
                ee_real_separated[:, i] += val
                ee_real_separated[:, j] += val
            ee_real_separated /= 2

        ee_recip, ei_recip = self.reciprocal_space_electron(configs.configs)
        ee = ee_real_separated.sum(axis=1) + ee_recip
        ei = ei_real_separated.sum(axis=1) + ei_recip
        return ee, ei

    def reciprocal_space_electron(self, configs):
        e_GdotR = gpu.cp.einsum(
            "hik,jk->hij", gpu.cp.asarray(configs), self.gpoints, optimize="greedy"
        )
        sum_e_sin = gpu.cp.sin(e_GdotR).sum(axis=1)
        sum_e_cos = gpu.cp.cos(e_GdotR).sum(axis=1)
        ee_recip = gpu.cp.dot(sum_e_sin**2 + sum_e_cos**2, self.gweight)
        coscos_sinsin = -self.ion_exp.real * sum_e_cos - self.ion_exp.imag * sum_e_sin
        ei_recip = 2 * gpu.cp.dot(coscos_sinsin, self.gweight)
        return ee_recip, ei_recip

    def reciprocal_space_electron_separated(self, configs):
        pass

    def save_separated(self, ee_recip, ei_recip, ee_real, ei_real):
        pass

    def energy(self, configs):
        r"""
        Compute Coulomb energy for a set of configs.

        .. math:: E_{\rm Coulomb} &= E_{\rm real+reciprocal}^{ee}
                + E_{\rm self+charged}^{ee}
                \\&+ E_{\rm real+reciprocal}^{e\text{-ion}}
                + E_{\rm self+charged}^{e\text{-ion}}
                \\&+ E_{\rm real+reciprocal}^{\text{ion-ion}}
                + E_{\rm self+charged}^{\text{ion-ion}}

        :parameter configs: electron positions (walkers)
        :type configs: (nconf, nelec, 3) PeriodicConfigs object
        :returns:
            * ee: electron-electron part
            * ei: electron-ion part
            * ii: ion-ion part
        :rtype: float, float, float
        """
        nelec = configs.configs.shape[1]
        ee, ei = self.ewald_electron(configs)
        ee += self.ee_const(nelec)
        ei += self.ei_const(nelec)
        ii = self.ion_ion + self.ii_const
        return gpu.asnumpy(ee), gpu.asnumpy(ei), gpu.asnumpy(ii)

    def energy_separated(self, configs):
        pass


def select_big(gpoints, cellvolume, alpha):
    pass


def generate_positive_gpoints(gmax, recvec):
    pass


def real_cij(dists, lattice_displacements, alpha):
    dists = gpu.cp.asarray(dists)
    r = gpu.cp.zeros(dists.shape[:-1])
    cij = gpu.cp.zeros(r.shape)
    for ld in lattice_displacements:
        r[:] = np.linalg.norm(dists + ld, axis=-1)
        cij += gpu.erfc(alpha * r) / r
    return cij
