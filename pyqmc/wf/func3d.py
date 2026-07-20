
import numpy as np
import pyqmc.gpu as gpu

""" 
Collection of 3d function objects. Each has a dictionary parameters, which corresponds
to any variational parameters the funtion has.

"""

@gpu.fuse()
def polypadevalue(r, beta, rcut):
    z = r / rcut
    p = ((3*z - 8) * z + 6) * z**2
    return (1 - p) / (1 + beta * p)


@gpu.fuse()
def polypadegradvalue(r, beta, rcut):
    z1 = r/rcut - 1
    p = (3 * z1 + 4) * z1**2 * z1 + 1
    obp = 1 / (1 + beta * p)
    grad_rvec = (z1 * obp)**2 * (-(1 + beta) * 12 / rcut**2) 
    value = (1 - p) * obp
    return grad_rvec, value


def polypadegradlap(r, beta, rcut):
    z1 = r/rcut - 1
    z12 = z1 * z1
    p = (3 * z12 + 4 * z1) * z12 + 1
    obp = 1 / (1 + beta * p)
    grad_rvec = -(1 + beta) * 12 / rcut**2 * obp**2 * z12
    lap = grad_rvec * (5 + 2 / z1 - 24 * beta * (z1 + 1)**2 * z12 * obp)
    return grad_rvec, lap


class PolyPadeFunction:

    def __init__(self, beta, rcut):
        self.parameters = {
            "beta": gpu.cp.asarray(beta),
            "rcut": gpu.cp.asarray(rcut),
        }

    def value(self, rvec, r):
        return polypadevalue(r, self.parameters["beta"], self.parameters["rcut"])

    def gradient_value(self, rvec, r):
        beta, rcut = self.parameters["beta"], self.parameters["rcut"]
        grad_rvec, value = polypadegradvalue(r, beta, rcut)
        grad = rvec * grad_rvec[..., np.newaxis]
        return grad, value

    def gradient_laplacian(self, rvec, r):
        beta, rcut = self.parameters["beta"], self.parameters["rcut"]
        grad_rvec, lap = polypadegradlap(r, beta, rcut)
        grad = rvec * grad_rvec[..., np.newaxis]
        return grad, lap

    def gradient(self, rvec, r):
        return self.gradient_value(rvec, r)[0]

    def laplacian(self, rvec, r):
        return self.gradient_laplacian(rvec, r)[1]

    def pgradient(self, rvec, r):
        r"""
        :returns: parameter gradient {'rcut': :math:`\frac{\partial b}{\partial r_{\rm cut}}`, 'beta': :math:`\frac{\partial b}{\partial \beta}`}
        :rtype: dictionary
        """
        z = r / self.parameters["rcut"]
        z1 = z - 1
        z12 = z1 * z1
        beta = self.parameters["beta"]

        p = (3 * z12 + 4 * z1) * z12 + 1
        obp = 1 / (1 + beta * p)
        dpdz = 12 * z * z12
        dbdp = -(1 + beta) * obp * obp
        derivrcut = dbdp * dpdz * (-z / self.parameters["rcut"])
        derivbeta = -p * (1 - p) * obp * obp
        pderiv = {"rcut": derivrcut, "beta": derivbeta}
        return pderiv


class CutoffCuspFunction:

    def __init__(self, gamma, rcut):
        self.parameters = {"gamma": gamma, "rcut": rcut}

    def value(self, rvec, r):
        y = r / self.parameters["rcut"]
        gamma = self.parameters["gamma"]
        y1 = y - 1
        p = (y1 * y1 * y1 + 1) / 3
        func = -p / (1 + gamma * p) + 1 / (3 + gamma)
        return func * self.parameters["rcut"]

    def gradient(self, rvec, r):
        rcut = self.parameters["rcut"]
        gamma = self.parameters["gamma"]
        r = r[..., np.newaxis]
        y = r / rcut
        y1 = y - 1

        a = y1 * y1
        b = (a * y1 + 1) / 3
        c = 1 / (1 + gamma * b) ** 2 / (rcut * r)

        grad = -rvec * a * c * rcut
        return grad

    def gradient_value(self, rvec, r):
        rcut = self.parameters["rcut"]
        gamma = self.parameters["gamma"]
        r = r[..., np.newaxis]
        y = r / rcut
        y1 = y - 1

        a = y1 * y1
        b = (a * y1 + 1) / 3
        ogb = 1 / (1 + gamma * b)
        c = ogb * ogb / (rcut * r)

        grad = -rvec * a * c * rcut
        value = -np.squeeze(b * ogb, axis=-1) + 1 / (3 + gamma)
        return grad, value * rcut

    def laplacian(self, rvec, r):
        return self.gradient_laplacian(rvec, r)[1]

    def gradient_laplacian(self, rvec, r):
        rcut = self.parameters["rcut"]
        gamma = self.parameters["gamma"]
        r = r[..., np.newaxis]
        y = r / rcut
        y1 = y - 1

        a = y1 * y1
        b = (a * y1 + 1) / 3
        c = 1 / (1 + gamma * b) ** 2 / r

        grad = -a * c * rvec
        temp = y1 - a * a * gamma / (1 + gamma * b)
        temp *= y
        temp += a
        lap = -c * 2 * temp
        return grad, np.squeeze(lap, axis=-1)


    def pgradient(self, rvec, r):
        r"""

        :parameter rvec: (nconf,...,3)
        :parameter r: (nconfig,...)
        :returns: parameter derivatives {'rcut': :math:`\frac{\partial b}{\partial r_{\rm cut}}`, 'gamma': :math:`\frac{\partial b}{\partial \gamma}`}
        :rtype: dict
        """
        rcut = self.parameters["rcut"]
        gamma = self.parameters["gamma"]
        y = r / rcut
        y1 = y - 1

        a = y1 * y1
        b = (a * y1 + 1) / 3
        ogb = 1 / (1 + gamma * b)
        c = a * ogb * ogb / (rcut * r)
        val = -b * ogb + 1 / (3 + gamma)

        dfdrcut = y * a * ogb * ogb + val
        dfdgamma = ((b * ogb) ** 2 - 1 / (3 + gamma) ** 2) * rcut
        func = {"rcut": dfdrcut, "gamma": dfdgamma}

        return func


def test_func3d_gradient(bf, delta=1e-5):
    pass


def test_func3d_laplacian(bf, delta=1e-5):
    pass


def test_func3d_gradient_laplacian(bf):
    pass


def test_func3d_gradient_value(bf):
    pass


def test_func3d_pgradient(bf, delta=1e-5):
    pass



class CutoffFunc3dEvaluator:
    def __init__(self, basis_functions, rcut):
        for b in basis_functions:
            assert b.parameters["rcut"] == rcut
        self.basis_functions = basis_functions
        self.rcut = rcut
        self.nbas = len(basis_functions)

    def __len__(self):
        return self.nbas

    def value(self, d, r):
        select = r < self.rcut
        out = gpu.cp.zeros((self.nbas, *r.shape))
        rselect = r[select]
        tmp = gpu.cp.zeros(r.shape)
        for l, b in enumerate(self.basis_functions):
            tmp[select] = b.value(None, rselect)
            out[l] = tmp

        return np.moveaxis(out, 0, -1)

    def _grad_x(self, d, r, funcs):
        d = gpu.cp.asarray(d)
        select = r < self.rcut
        dselect = d[select]
        rselect = r[select]
        gradsel = gpu.cp.zeros((*rselect.shape, self.nbas, 3))
        scalsel = gpu.cp.zeros((*rselect.shape, self.nbas)) # lap or val
        for l, f in enumerate(funcs):
            gradsel[..., l, :], scalsel[..., l] = f(dselect, rselect)
        grad = gpu.cp.zeros((*r.shape, self.nbas, 3))
        scal = gpu.cp.zeros((*r.shape, self.nbas))
        grad[select] = gradsel
        scal[select] = scalsel
        return grad, scal

    def gradient_value(self, d, r):
        funcs = [b.gradient_value for b in self.basis_functions]
        return self._grad_x(d, r, funcs)

    def gradient_laplacian(self, d, r):
        funcs = [b.gradient_laplacian for b in self.basis_functions]
        g, l = self._grad_x(d, r, funcs)
        return g, l[..., np.newaxis]
    
    def gradient(self, d, r):
        return self.gradient_value(d, r)[0]

    def laplacian(self, d, r):
        return self.gradient_laplacian(d, r)[1]

    def pgradient(self, d, r):
        raise NotImplementedError()
