
import numpy as np


class RawDistance:

    def __init__(self):
        """ """
        pass

    def dist_i(self, a, b):
        assert (
            len(b.shape) <= 2
        ), f"dist_i argument b has {len(b.shape)} dimensions -- can have max 2"
        return b[:, np.newaxis, :] - a

    def dist_matrix(self, configs):
        """
        All pairwise distances within the set of positions.

        Returns:

          dist: array of size nconf x n(n-1)/2 x 3

          ij : list of size n(n-1)/2 tuples that document i,j
        """
        nconf, n = configs.shape[:2]
        npairs = int(n * (n - 1) / 2)
        if npairs == 0:
            return np.zeros((nconf, 0, 3)), []

        vs = []
        ij = []
        for i in range(n):
            vs.append(self.dist_i(configs[:, i + 1 :, :], configs[:, i, :]))
            ij.extend([(i, j) for j in range(i + 1, n)])
        vs = np.concatenate(vs, axis=1)

        return vs, ij

    def pairwise(self, config1, config2):
        """
        All pairwise distances from config1 to config2
        Parameters:
            config1 (m1, n1, 3): m1 may be 1, e.g. for all atoms to all electrons
            config2 (m2, n2, 3): m2 must equal m1 if neither equals 1
        Returns:

          dist: array (nconf, n1, n2, 3)
        """
        m1, n1 = config1.shape[:2]
        m2, n2 = config2.shape[:2]
        assert (
            m1 == m2 or m1 == 1 or m2 == 1
        ), f"can't broadcast first axis {m1} and {m2}"
        if n1 == 0 or n2 == 0:
            return np.zeros((config1.shape[0], 0, 3))
        vs = config2[:, np.newaxis, :] - config1[:, :, np.newaxis]
        return vs


def _is_diagonal(M, tol):
    pass


class MinimalImageDistance(RawDistance):

    def __init__(self, latvec):
        """latvec should be a 3x3 set of lattice vectors, each row is a vector
        One strategy:
        * Find reduced basis
        * Find Wigner-Seitz cell
        * Find which parallelpiped units the WS cell interacts with
        * Build list of lattice points to consider

        Can also do something smarter by dividing the unit cell up into pieces that need to be determined or not.
        """
        ortho_tol = 1e-10
        diagonal = _is_diagonal(latvec, ortho_tol)
        self.dimension = latvec.shape[-1]
        if diagonal:
            self._minimal_dist = self.diagonal_dist
        else:
            L_ovlp = np.dot(latvec, latvec.T)
            orthogonal = _is_diagonal(L_ovlp, ortho_tol)
            if orthogonal:
                self._minimal_dist = self.orthogonal_dist
            else:
                self._minimal_dist = self.general_dist
        self._latvec = latvec
        self._invvec = np.linalg.inv(latvec)
        mesh_grid = np.meshgrid(
            *[np.array(range(self.dimension)) for _ in range(self.dimension)]
        )
        self.point_list = np.stack([m.ravel() for m in mesh_grid], axis=0).T - 1
        self.shifts = np.dot(self.point_list, self._latvec)

    def dist_i(self, a, b):
        assert (
            len(b.shape) <= 2
        ), f"dist_i argument b has {len(b.shape)} dimensions -- can have max 2"
        return self._minimal_dist(b[:, np.newaxis, :] - a)

    def pairwise(self, a, b):
        return self._minimal_dist(super().pairwise(a, b))

    def general_dist(self, d1):
        pass

    def orthogonal_dist(self, d1):
        pass

    def diagonal_dist(self, d1):
        pass
