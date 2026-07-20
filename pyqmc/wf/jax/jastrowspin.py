import jax
import jax.numpy as jnp
import numpy as np
from functools import partial
import pyqmc.wftools
from typing import NamedTuple


class BasisParameters(NamedTuple):
    beta_a: float
    beta_b: float
    ion_cusp: list
    rcut: float
    gamma: float


class CoefficientParameters(NamedTuple):
    acoeff: jax.Array
    bcoeff: jax.Array


pass
pass
pass
pass


def polypade(rij, beta, rcut):
    pass


def cutoffcusp(rij, gamma, rcut):
    pass


def polypade_grad(rij, beta, rcut):
    pass


def cutoffcusp_grad(rij, gamma, rcut):
    pass


def minimum_image(rij_vecs, lattice_vectors):
    pass


def partial_basis_sum(elec_coord, coords, coeff, basis, param, rcut, wrap_vecs):
    pass


def partial_basis_sum_grad(elec_coord, coords, coeff, basis_grad, param, rcut, wrap_vecs):
    pass


def vmap_basis(basis):
    """
    Maps basis functions (polypade or cutoffcusp) or their derivatives over their parameters
    """
    return jax.vmap(
        jax.vmap(basis, in_axes=(0, None, None), out_axes=0), # [(n,), float, float] -> (n,)
        in_axes=(None, 0, None), 
        out_axes=1
    ) # [(n,), (nbasis,), float] -> (n, nbasis)


polypade_vm = vmap_basis(polypade)
cutoffcusp_vm = vmap_basis(cutoffcusp)
polypade_grad_vm = vmap_basis(polypade_grad)
cutoffcusp_grad_vm = vmap_basis(cutoffcusp_grad)


def compute_bdiag_corr(mol, basis_params, parameters):
    pass


def evaluate_jastrow(mol, basis_params, partial_sum_evaluators, parameters, coords):
    pass


def evaluate_testvalue(mol, partial_sum_evaluators, parameters, coords_old, e, spin, epos):
    pass


def evaluate_derivative(mol, partial_sum_derv_evaluators, parameters, coords_up, coords_dn, spin, epos):
    pass


def evaluate_pgradient(mol, basis_params, partial_sum_pgrad_evaluators, parameters, coords):
    pass


def create_jastrow_evaluator(mol, basis_params):
    pass


class _parameterMap:
    def __init__(self, jax_parameters, has_ion_cusp):
        self.has_ion_cusp = has_ion_cusp
        self.jax_parameters = jax_parameters
        if self.has_ion_cusp:
            self.parameters= {'acoeff': np.asarray(self.jax_parameters.acoeff), 
                              'bcoeff': np.asarray(self.jax_parameters.bcoeff)}
        else:
            self.parameters= {'acoeff': np.asarray(self.jax_parameters.acoeff[:, 1:, :]), 
                              'bcoeff': np.asarray(self.jax_parameters.bcoeff)}

    def __setitem__(self, key, item):
        self.parameters[key] = item
        if self.has_ion_cusp:
            self.jax_parameters = CoefficientParameters(jnp.array(self.parameters['acoeff']),
                                                        jnp.array(self.parameters['bcoeff']))
        else:
            padded_acoeff = np.pad(self.parameters['acoeff'], ((0,0), (1,0), (0,0)))
            self.jax_parameters = CoefficientParameters(jnp.array(padded_acoeff),
                                                        jnp.array(self.parameters['bcoeff']))

    def __getitem__(self, key):
        return self.parameters[key]

    def __repr__(self):
        return repr(self.parameters)

    def __len__(self):
        return len(self.parameters)

    def __delitem__(self, key):
        raise NotImplementedError("Cannot delete parameters")

    def clear(self):
        raise NotImplementedError("Cannot clear parameters")

    def copy(self):
        return self.parameters.copy()

    def has_key(self, k):
        pass

    def update(self, *args, **kwargs):
        raise NotImplementedError("Cannot update parameters")

    def keys(self):
        return self.parameters.keys()

    def values(self):
        return self.parameters.values()


class JAXJastrowSpin:
    def __init__(self, mol, ion_cusp=None, na=4, nb=3, rcut=None, gamma=None, beta0_a=0.2, beta0_b=0.5):
        self._mol = mol
        self._init_params(ion_cusp, na, nb, rcut, gamma, beta0_a, beta0_b)
        self.dtype = float
        self._recompute, self._testvalue, self._testvalue_aux, self._gradient, \
            self._hessian, self._pgradient = create_jastrow_evaluator(self._mol, self.basis_params)


    def _init_params(self, ion_cusp, na, nb, rcut, gamma, beta0_a, beta0_b):
        pass
        

    def recompute(self, configs):
        self._configscurrent = configs.copy()
        _configs = jnp.array(configs.configs)
        a, b, self._logj = self._recompute(self.parameters.jax_parameters, _configs)
        return jnp.ones(len(self._logj)), self._logj


    def updateinternals(self, e, epos, configs, mask=None, saved_values=None):
        """
        Update the saved log Jastrow value.
        """
        if mask is None:
            mask = [True] * self._configscurrent.configs.shape[0]
        jnpmask = jnp.array(mask, dtype=bool)
        if saved_values is None:
            delta_logj = self.testvalue(e, epos)[1]
        else:
            delta_logj = saved_values
        delta_logj = delta_logj.at[jnp.logical_not(jnpmask)].set(0)
        self._logj += delta_logj
        self._configscurrent.move(e, epos, mask)


    def value(self):
        return jnp.ones(len(self._logj)), self._logj


    def testvalue(self, e, epos, mask=None):
        """
        Compute the test value (:math:`\log (J(\vec{R}') / J(\vec{R}))`) for a single-electron update.
        epos.configs can have shape (nconfig, 3) or (nconfig, naip, 3).
        The second return value is delta log Jastrow, used as saved_values for updateinternals()
        """
        if mask is None:
            mask = [True] * self._configscurrent.configs.shape[0]
        jnpmask = jnp.array(mask, dtype=bool)
        _configs_old = jnp.array(self._configscurrent.configs)
        _epos = jnp.array(epos.configs)
        spin = int(e >= self._mol.nelec[0])
        if len(_epos.shape) == 2:
            evaluator = self._testvalue
        else:
            evaluator = self._testvalue_aux
        testval = evaluator(self.parameters.jax_parameters, _configs_old, e, spin, _epos)[jnpmask]
        return testval, jnp.log(testval)


    def testvalue_many(self, e, epos, mask=None):
        pass


    def _split_configs(self, e):
        """
        Split the configurations according to spin and remove electron e, helper function for
        computing gradient and laplacian.
        """
        _configs = jnp.array(self._configscurrent.configs)
        spin = int(e >= self._mol.nelec[0])
        nelec = self._mol.nelec[0] + self._mol.nelec[1]

        mask = jnp.arange(nelec) != e
        nup, ndn = self._mol.nelec
        nup = nup - (1-spin)
        ndn = ndn - spin
        configs_up = _configs[:, mask, :][:, :nup, :]
        configs_dn = _configs[:, mask, :][:, nup:, :]
        return configs_up, configs_dn, spin


    def gradient(self, e, epos):
        """
        :math:`\frac{\nabla_e J(\vec{R})}{J(\vec{R})} = \nabla_e \log J(\vec{R})`.
        """
        configs_up, configs_dn, spin = self._split_configs(e)
        _epos = jnp.array(epos.configs)
        return self._gradient(self.parameters.jax_parameters, configs_up, configs_dn, spin, _epos).T


    def gradient_value(self, e, epos):
        grad = self.gradient(e, epos)
        testval, delta_logj = self.testvalue(e, epos)
        return grad, testval, delta_logj


    def gradient_laplacian(self, e, epos):
        """
        :math:`\frac{\nabla_e^2 J(\vec{R})}{J(\vec{R})} = \nabla_e^2 \log J(\vec{R}) + |\nabla_e \log J(\vec{R})|^2.`
        """
        configs_up, configs_dn, spin = self._split_configs(e)
        _epos = jnp.array(epos.configs)
        grad = self._gradient(self.parameters.jax_parameters, configs_up, configs_dn, spin, _epos).T
        lap = jnp.trace(
            self._hessian(self.parameters.jax_parameters, configs_up, configs_dn, spin, _epos), 
            axis1=1, axis2=2
        ) + jnp.sum(grad**2, axis=0)
        return grad, lap
    
    def laplacian(self, e, epos):
        """
        :math:`\frac{\nabla_e^2 J(\vec{R})}{J(\vec{R})} = \nabla_e^2 \log J(\vec{R}) + |\nabla_e \log J(\vec{R})|^2.`
        """
        return self.gradient_laplacian(e, epos)[1]
    

    def pgradient(self):
        _configs = jnp.array(self._configscurrent.configs)
        a_pgrad, b_pgrad = self._pgradient(self.parameters.jax_parameters, _configs)
        if self.has_ion_cusp:
            return {
                "acoeff": a_pgrad,
                "bcoeff": b_pgrad,
            }
        else:
            return {
                "acoeff": a_pgrad[:, :, 1:, :],
                "bcoeff": b_pgrad,
            }
    