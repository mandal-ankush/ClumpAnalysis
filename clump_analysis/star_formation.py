"""Star formation regulated by turbulence (Federrath & Klessen 2012; Mandal et al. 2021)."""
import numpy as np
from scipy.special import erf


def sfr_per_freefall(alpha, mach, epsilon=0.015, phi_x=0.19, phi_t=2.04, b=0.5):
    """Fraction of the clump mass that forms stars per freefall time.

    The gas density in a clump follows a lognormal distribution, whose width depends on the
    Mach number. Only gas above a critical density, set by the virial parameter alpha and the
    Mach number, collapses.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_s = np.sqrt(np.log(1. + b**2*mach**2))            # dispersion of s = ln(rho/rho_0)
        s_crit  = np.log((np.pi**2/5.)*phi_x**2*alpha*mach**2)  # critical log-density
        return (0.5*epsilon/phi_t)*np.exp((3./8.)*sigma_s**2) \
               * (1. + erf((sigma_s**2 - s_crit)/np.sqrt(2.*sigma_s**2)))
