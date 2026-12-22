"""Physical constants (cgs) and code units."""
from dataclasses import dataclass

c     = 2.99792e10
pc    = 3.086e18
G     = 6.674e-8
M_sun = 1.989e33
kB    = 1.38e-16
amu   = 1.6605e-24
year  = 365.25*24.*3600.


@dataclass(frozen=True)
class Units:
    """Code units of the simulation; the defaults are those of Mandal et al. (2021)."""
    rho_norm: float = 0.6165*amu   # density [g/cm^3]; mean mass per particle for n = 1 cm^-3
    len_norm: float = 1e3*pc       # length [cm]
    vel_norm: float = c            # velocity [cm/s]

    @property
    def prs_norm(self):
        return self.rho_norm*self.vel_norm**2
