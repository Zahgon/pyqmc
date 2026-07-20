import jax
import jax.numpy as jnp
from functools import partial
import pyqmc.pyscftools
from pyqmc.wf.jax import gto
import pyscf.gto 
from typing import NamedTuple
import numpy as np
import time 


class SlaterState(NamedTuple):
    mo_values: jnp.ndarray # Nelec, norbs
    sign : jnp.ndarray  # float
    logabsdet : jnp.ndarray # float
    inverse: jnp.ndarray # nelec_s, nelec_s


class DeterminantParameters(NamedTuple):
    ci_coeff: jnp.ndarray
    mo_coeff_alpha: jnp.ndarray
    mo_coeff_beta: jnp.ndarray

class DeterminantExpansion(NamedTuple):
    mapping_up: jnp.ndarray  # mapping of the determinants to the ci_coeff
    mapping_down: jnp.ndarray 
    determinants_up: jnp.ndarray #Orbital occupancy for each up/down determinant
    determinants_down: jnp.ndarray 



def _compute_one_determinant(mos, det):
    pass

vmap_determinants = jax.vmap(_compute_one_determinant, in_axes = (None,0), out_axes = 0)

def _compute_inverse(mos, det):
    pass

vmap_inverse = jax.vmap(_compute_inverse, in_axes = (None,0), out_axes = 0)


def compute_determinants(mo_coeff: jnp.ndarray, # nbasis, norb
                        gto_evaluator,  #basis evaluator that returns nelec, nbasis
                        determinants: jnp.ndarray,  # (ndet, norb) what 
                        xyz ) -> SlaterState:
    pass

def compute_values_from_determinants(expansion: DeterminantExpansion,
                                     det_params: DeterminantParameters,
                                     dets_up: SlaterState,
                                     dets_down: SlaterState,):
    
    logdets = jnp.take(dets_up.logabsdet, expansion.mapping_up) \
            + jnp.take(dets_down.logabsdet, expansion.mapping_down) # ndet
    signdets = jnp.take(dets_up.sign, expansion.mapping_up) \
             * jnp.take(dets_down.sign, expansion.mapping_down) #ndet
    ref = jnp.max(logdets)
    values = jnp.sum(det_params.ci_coeff *signdets* jnp.exp(logdets - ref)) # scalar
    return jnp.sign(values), jnp.log(jnp.abs(values))+ref

compute_values_from_determinants = jax.vmap(compute_values_from_determinants, in_axes = (None,None,0,0), out_axes = (0,0))


def evaluate_expansion(gto_evaluator, #function (N,3) -> (N,nbasis)
                       expansion: DeterminantExpansion,
                       nelec: jnp.ndarray, # (2,)
                       det_params: DeterminantParameters,
                       xyz:jnp.ndarray, # (nelec, 3)
                       ):
    pass





def _determinant_lemma(mos, inverse, det, e):
    pass
vmap_lemma = jax.vmap(_determinant_lemma, in_axes = (None,0,0,None), out_axes = 0) # over determinants


def testvalue_up(gto_evaluator, #function (3) -> (nbasis)
              expansion: DeterminantExpansion, 
              det_params: DeterminantParameters,
              dets_up: SlaterState,
              dets_down: SlaterState,
              e, # electron number
              xyz: jnp.ndarray 
):
    pass


def testvalue_down(gto_evaluator, #function (3) -> (nbasis)
              expansion: DeterminantExpansion, 
              det_params: DeterminantParameters,
              dets_up: SlaterState,
              dets_down: SlaterState,
              e, # electron number
              xyz: jnp.ndarray 
):
    pass


def _sherman_morrison_row(e: int, 
                          inverse: jnp.ndarray, # nelec_s, nelec_s
                          mos: jnp.ndarray, # nelec_s
                          determinant: jnp.ndarray # nelec_s
                          ): 
    pass

sherman_morrison_row = jax.vmap(
                  jax.vmap(_sherman_morrison_row, in_axes = (None, 0, None, 0), out_axes = (0,0)),
             in_axes=(None, 0, 0, None), out_axes=(0,0))
sherman_morrison_row = jax.jit(sherman_morrison_row)



def create_wf_evaluator(mol, mf, det_tol=1e-9, nimages=2, mc = None):
    pass


class _parameterMap:
    def __init__(self, jax_parameters):
        self.jax_parameters = jax_parameters
        self.parameters= {'det_coeff': np.asarray(self.jax_parameters[0]), 
                          'mo_coeff_alpha': np.asarray(self.jax_parameters[1]), 
                          'mo_coeff_beta': np.asarray(self.jax_parameters[2]) }

    def __setitem__(self, key, item):
        self.parameters[key] = item
        self.jax_parameters = DeterminantParameters(jnp.array(self.parameters['det_coeff']),
                                                jnp.array(self.parameters['mo_coeff_alpha']),
                                                jnp.array(self.parameters['mo_coeff_beta']))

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


class JAXSlater:
    def __init__(self, mol, mf, nimages=2, det_tol=1e-9, mc = None):
        _parameters, self.expansion, (self._recompute, self._pgradient), \
        (_testvalue_up, _testvalue_down, _grad_up, _grad_down, _lap_up, _lap_down, _batch_up, _batch_down),\
              = create_wf_evaluator(mol, mf, det_tol=det_tol, nimages=nimages, mc = mc)
        self._testvalue=(_testvalue_up, _testvalue_down)
        self._testvalue_batch = (_batch_up, _batch_down)
        self._grad = (_grad_up, _grad_down)
        self._lap = (_lap_up, _lap_down)
        self._nelec = tuple(mol.nelec)
        self.parameters = _parameterMap(_parameters)
        self.dtype = float
        self._cached_pad_ecp = 0

    def recompute(self, configs):        
        self.xyz = configs.configs.copy()
        xyz = jnp.array(configs.configs)
        self._sign, self._logabs, self._dets_up, self._dets_down = self._recompute(self.parameters.jax_parameters, xyz)
        return self._sign, self._logabs
    
    def value(self):
        """
        Return the value of the wavefunction at the current position
        """
        return self._sign, self._logabs
    
    def updateinternals(self, e, epos, configs, mask=None, saved_values=None):
        """
        Update the internal state of the wavefunction given that electron e has been moved to epos
        """
        spin = int(e >= self._nelec[0] )
        e = e - self._nelec[0]*spin
        if mask is None:
            mask = np.ones((configs.configs.shape[0],), dtype=bool)
        self.xyz[mask, e, :] = epos.configs[mask]

        if saved_values is None:
            self.recompute(configs)
            return
        
        
        if mask is None: 
            mask = jnp.ones((configs.configs.shape[0],), dtype=bool)

        if spin ==0:
            ratio, inverse = sherman_morrison_row(e, self._dets_up.inverse, saved_values, self.expansion.determinants_up)
            newsigns = jnp.sign(ratio)*self._dets_up.sign
            newlogabs = self._dets_up.logabsdet + jnp.log(jnp.abs(ratio))
            inverse = jnp.where(mask[:,jnp.newaxis, jnp.newaxis, jnp.newaxis], inverse, self._dets_up.inverse)
            
            newsigns = jnp.where(mask[:,jnp.newaxis], newsigns, self._dets_up.sign)
            newlogabs = jnp.where(mask[:,jnp.newaxis], newlogabs, self._dets_up.logabsdet)
            self._dets_up = SlaterState(None, newsigns, newlogabs, inverse)

        else:
            ratio, inverse = sherman_morrison_row(e, self._dets_down.inverse, saved_values, self.expansion.determinants_down)
            newsigns = jnp.sign(ratio)*self._dets_down.sign
            newlogabs = self._dets_down.logabsdet + jnp.log(jnp.abs(ratio))
            inverse = jnp.where(mask[:,jnp.newaxis, jnp.newaxis, jnp.newaxis], inverse, self._dets_down.inverse)
            newsigns = jnp.where(mask[:,jnp.newaxis], newsigns, self._dets_down.sign)  # (nconf, ndet)
            newlogabs = jnp.where(mask[:,jnp.newaxis], newlogabs, self._dets_down.logabsdet)
            self._dets_down = SlaterState(None, newsigns, newlogabs, inverse)

        self._sign, self._logabs =  compute_values_from_determinants(self.expansion,
                                                                    self.parameters.jax_parameters,
                                                                    self._dets_up, 
                                                                    self._dets_down)

    

    def testvalue(self, e, epos, mask=None):
        xyz = jnp.array(epos.configs)
        spin = int(e >= self._nelec[0] )
        e = e - self._nelec[0]*spin
        if len(xyz.shape) ==3 and mask is not None: # This is an optimization for ECPs. 
            if True:
                nmask = np.sum(mask)
                if self._cached_pad_ecp < nmask:
                    self._cached_pad_ecp = int(nmask*1.1)
                xyz = jnp.pad(xyz[mask], ((0, self._cached_pad_ecp-nmask), (0,0), (0,0)), mode='empty')
                det_up = SlaterState(None, 
                                     jnp.pad(self._dets_up.sign[mask], ((0, self._cached_pad_ecp-nmask), (0,0)), mode='constant'),
                                     jnp.pad(self._dets_up.logabsdet[mask], ((0, self._cached_pad_ecp-nmask), (0,0)), mode='constant'),
                                     jnp.pad(self._dets_up.inverse[mask], ((0, self._cached_pad_ecp-nmask), (0,0), (0,0), (0,0)), mode='constant'))
                det_down = SlaterState(None,    
                                        jnp.pad(self._dets_down.sign[mask], ((0, self._cached_pad_ecp-nmask), (0,0)), mode='constant'),
                                        jnp.pad(self._dets_down.logabsdet[mask], ((0, self._cached_pad_ecp-nmask), (0,0)), mode='constant'),
                                        jnp.pad(self._dets_down.inverse[mask], ((0, self._cached_pad_ecp-nmask), (0,0), (0,0), (0,0)), mode='constant'))
                newvals, saved = self._testvalue_batch[spin](self.parameters.jax_parameters, det_up, det_down, e, xyz)
                ret = np.array(newvals)[:nmask,:], None
                return ret
            else:
                newvals, saved = self._testvalue_batch[spin](self.parameters.jax_parameters, self._dets_up, self._dets_down, e, xyz)
                return np.array(newvals)[mask], saved
        else: 
            newvals, saved = self._testvalue[spin](self.parameters.jax_parameters, self._dets_up, self._dets_down, e, xyz)
            if mask is not None:
                return np.array(newvals)[mask], saved
            return newvals, saved

    def gradient(self, e, epos, mask=None):
        xyz = jnp.array(epos.configs)
        spin = int(e >= self._nelec[0] )
        e = e - self._nelec[0]*spin
        grad, saved = self._grad[spin](self.parameters.jax_parameters, self._dets_up, self._dets_down, e, xyz) # pyqmc wants (3, nconfig)
        return np.asarray(grad[:,1:].T/grad[:,0])
    

    def gradient_value(self, e, epos):
        xyz = jnp.array(epos.configs)
        spin = int(e >= self._nelec[0] )
        e = e - self._nelec[0]*spin
        derivatives, saved = self._grad[spin](self.parameters.jax_parameters, self._dets_up, self._dets_down, e, xyz) # pyqmc wants (3, nconfig)
        convert = derivatives[:,1:].T/derivatives[:,0], derivatives[:,0], saved[:,0, :] 
        return convert


    def gradient_laplacian(self, e, epos):
        xyz = jnp.array(epos.configs)
        spin = int(e >= self._nelec[0] )
        e = e - self._nelec[0]*spin
        laplacian, saved = self._lap[spin](self.parameters.jax_parameters, self._dets_up, self._dets_down, e, xyz)
        return np.array(laplacian[:,1:4].T/laplacian[:,0]), np.asarray(laplacian[:,4]/laplacian[:,0])

    def laplacian(self, e, epos, mask=None):
        xyz = jnp.array(epos.configs)
        spin = int(e >= self._nelec[0] )
        e = e - self._nelec[0]*spin
        lap, saved = self._lap[spin](self.parameters.jax_parameters, self._dets_up, self._dets_down, e, xyz)
        return lap[:,4].T/lap[:,0]
    
    def pgradient(self):
        xyz = jnp.array(self.xyz)
        grads =  self._pgradient(self.parameters.jax_parameters, xyz)  #[1] # sign, log, dets_up, dets_down
        return {'det_coeff': np.array(grads[0]), 
                'mo_coeff_alpha': np.array(grads[1]), 
                'mo_coeff_beta': np.array(grads[2])}
        


