"""Gravitational energy of an isolated clump."""
from functools import lru_cache

import numpy as np
from scipy import fft

from .units import G


@lru_cache
def mean_inverse_distance(dx, dy, dz, n=64):
    """Average of 1/|r - r'| over all pairs of points inside one cell."""
    u = (np.arange(n) + 0.5)/n
    w = 2.*(1. - u)/n                      # distribution of the separation along one axis
    r = np.sqrt((u*dx)**2 + (u*dy)[:, None]**2 + (u*dz)[:, None, None]**2)
    return float(np.sum(w*w[:, None]*w[:, None, None]/r))


def gravitational_energy(mass, cell):
    """Energy -G/2 sum_ij m_i m_j/r_ij of the masses [g] on a grid [z, y, x]; cell sizes in cm.

    The sum over all pairs of cells is a convolution, which is computed with FFTs. The grid is
    doubled along each axis, so that the clump does not feel its periodic images.
    """
    n = [fft.next_fast_len(2*m - 1, real=True) for m in mass.shape]
    z, y, x = (np.minimum(np.arange(m), m - np.arange(m))*d for m, d in zip(n, cell[::-1]))
    r = np.sqrt(x**2 + y[:, None]**2 + z[:, None, None]**2)
    r[0, 0, 0] = 1.
    kernel = 1./r
    kernel[0, 0, 0] = mean_inverse_distance(*cell)

    M_tot = mass.sum()                     # avoids very large numbers in the transforms
    m_k = fft.rfftn(mass/M_tot, n, workers=-1)
    phi = fft.irfftn(m_k*fft.rfftn(kernel, workers=-1), n, workers=-1)
    phi = phi[tuple(slice(m) for m in mass.shape)]
    return -0.5*G*M_tot**2*np.sum(phi*mass/M_tot)
