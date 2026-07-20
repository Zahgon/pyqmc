

class NoGPUFoundError(Exception):
    pass



if False:
    try:
        import cupy as cp
        from cupy import get_array_module, asnumpy, fuse
        from cupyx.scipy.special import erfc, erf

        if not cp.cuda.is_available():
            raise NoGPUFoundError
    except (ModuleNotFoundError, NoGPUFoundError) as e:
        import numpy as cp
        from scipy.special import erfc, erf

        def get_array_module(a):
            pass

        def asnumpy(a):
            return a

        def fuse():
            return lambda x: x

import numpy as cp
from scipy.special import erfc, erf

def get_array_module(a):
    pass

def asnumpy(a):
    return a

def fuse():
    return lambda x: x
