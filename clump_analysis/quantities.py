"""Mass, energies, turbulence and star formation rate of every clump."""
import numpy as np
import pandas as pd
from scipy import ndimage

from .gravity import gravitational_energy
from .star_formation import sfr_per_freefall
from .units import G, M_sun, Units, kB, pc, year


def clump_quantities(snap, acc, min_cell=1000, units=Units(), half=False, **sfr_parameters):
    """Table with one row per clump.

    snap      Snapshot in code units
    acc       clump number of each cell; -1 is no clump
    min_cell  smallest number of cells of a clump
    half      E_grav = sum(phi*M) as in Mandal et al. (2021) by default; True includes the
              factor 1/2, which counts each pair of cells once

    Other arguments are passed to sfr_per_freefall.
    """
    if acc.shape != snap.rho.shape:
        raise ValueError(f"clump numbers have shape {acc.shape}, the density {snap.rho.shape}")
    boxes  = ndimage.find_objects(np.maximum(acc, 0))
    number = np.bincount(acc[acc > 0], minlength=1)
    rows = [_quantities(snap, acc, clump, boxes[clump-1], units, half)
            for clump in np.flatnonzero(number >= max(min_cell, 1))]
    table = pd.DataFrame(rows, columns=COLUMNS).set_index("clump").astype(float)
    table["n_cell"] = table["n_cell"].astype(int)

    table["SFR_ff"] = sfr_per_freefall(table["alpha_vir"], table["Mach_rms"], **sfr_parameters)
    table["SFR"]    = table["mass"]*table["SFR_ff"]/table["t_ff"]
    return table


COLUMNS = ["clump", "n_cell", "mass", "n_mean", "radius", "area", "R_cm", "T_mean", "sigma_v",
           "Mach_mean", "Mach_rms", "E_kin", "E_grav", "E_th", "alpha_vir", "t_ff"]


def _quantities(snap, acc, clump, box, units, half):
    """Quantities of one clump, using only the box of cells around it."""
    inside  = acc[box] == clump
    cell    = [d*units.len_norm for d in snap.cell]
    vol     = np.prod(cell)

    rho = snap.rho[box][inside].astype(float)*units.rho_norm
    prs = snap.prs[box][inside].astype(float)*units.prs_norm
    vel = np.array([v[box][inside] for v in (snap.vx, snap.vy, snap.vz)], float)*units.vel_norm
    M   = rho*vol
    T   = prs*units.rho_norm/(rho*kB)
    cs2 = prs/rho                                             # isothermal sound speed squared

    mass = M.sum()
    Vcm  = np.average(vel, axis=1, weights=M)                 # velocity of the center of mass
    sig2 = np.average((vel - Vcm[:, None])**2, axis=1, weights=M).sum()

    k, j, i = np.nonzero(inside)
    x_cm = np.average(snap.x[box[2]][i], weights=M)
    y_cm = np.average(snap.y[box[1]][j], weights=M)

    M_box = np.zeros(inside.shape)
    M_box[inside] = M
    Eg = gravitational_energy(M_box, tuple(cell))*(1. if half else 2.)
    Ek = 0.5*mass*sig2

    return {"clump":     clump,
            "n_cell":    len(M),
            "mass":      mass/M_sun,
            "n_mean":    rho.mean()/units.rho_norm,
            "radius":    (3.*len(M)*vol/(4.*np.pi))**(1./3.)/pc,
            "area":      inside.any(axis=0).sum()*cell[0]*cell[1]/pc**2,
            "R_cm":      np.hypot(x_cm, y_cm),
            "T_mean":    np.average(T, weights=M),
            "sigma_v":   np.sqrt(sig2)/1e5,
            "Mach_mean": np.sqrt(sig2)/np.average(np.sqrt(cs2), weights=M),
            "Mach_rms":  np.sqrt(sig2/np.average(cs2, weights=M)),
            "E_kin":     Ek,
            "E_grav":    Eg,
            "E_th":      1.5*np.sum(M*cs2),
            "alpha_vir": 2.*Ek/abs(Eg),
            "t_ff":      np.sqrt(3.*np.pi/(32.*G*rho.mean()))/year}
