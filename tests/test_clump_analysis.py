"""Tests against cases with known answers. Run with `python3 -m pytest`."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from clump_analysis import (Snapshot, Units, clump_quantities, gravitational_energy,
                            sfr_per_freefall)
from clump_analysis.units import G, M_sun, amu, kB, pc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNITS = Units(rho_norm=0.6165*amu, len_norm=pc, vel_norm=1e5)      # cm^-3, pc and km/s


def sphere(n, radius=0.4):
    """Cells inside a sphere in a box of size 1."""
    x = (np.arange(n) + 0.5)/n - 0.5
    return x**2 + x[:, None]**2 + x[:, None, None]**2 < radius**2


def snapshot(rho, vel=(0., 0., 0.), temperature=100., dx=1.):
    x = [(np.arange(n) + 0.5)*dx for n in rho.shape[::-1]]
    v = [np.broadcast_to(np.asarray(q, float), rho.shape) for q in vel]
    prs = rho*kB*temperature/UNITS.prs_norm
    return Snapshot(*x, rho, *v, prs)


def test_energy_of_two_points():
    mass = np.zeros((4, 5, 6))
    mass[0, 0, 0] = 2.
    only_first = gravitational_energy(mass, (1., 1., 1.))
    mass[3, 4, 5] = 3.
    second = gravitational_energy(np.full((1, 1, 1), 3.), (1., 1., 1.))
    pair = gravitational_energy(mass, (1., 1., 1.)) - only_first - second
    assert pair == pytest.approx(-G*2.*3./np.sqrt(3**2 + 4**2 + 5**2))


def test_energy_converges_to_uniform_sphere():
    errors = []
    for n in (16, 64):
        mass = sphere(n)*1.
        mass /= mass.sum()
        errors.append(abs(gravitational_energy(mass, (1./n,)*3)/(-0.6*G/0.4) - 1.))
    assert errors[1] < 0.005 and errors[1] < errors[0]


def test_energy_with_flat_cells():
    n = 48
    inside = sphere(n)[:, ::2, :]*1.                 # cells twice as long along y
    energy = gravitational_energy(inside/inside.sum(), (1./n, 2./n, 1./n))
    assert energy == pytest.approx(-0.6*G/0.4, rel=0.02)


def test_mass_motion_and_temperature():
    rho = np.full((8, 8, 8), 200.)
    acc = np.full(rho.shape, -1)
    acc[2:6, 2:6, 2:6] = 1
    vx = np.where(np.arange(8) % 2, 13., 7.)         # 10 +- 3 km/s
    t = clump_quantities(snapshot(rho, (vx, 5., 0.)), acc, 1, UNITS).loc[1]
    assert t.n_cell == 64 and t.area == pytest.approx(16.)
    assert t.mass == pytest.approx(64*200*0.6165*amu*pc**3/M_sun)
    assert t.sigma_v == pytest.approx(3.)            # the bulk motion does not count
    assert t.T_mean == pytest.approx(100.)
    sound_speed = np.sqrt(kB*100./(0.6165*amu))/1e5
    assert t.Mach_rms == pytest.approx(3./sound_speed)
    assert t.E_th == pytest.approx(1.5*t.mass*M_sun*(sound_speed*1e5)**2)


def test_virial_parameter_of_sphere():
    """With the factor 1/2, alpha = 5 sigma_v^2 R/(3 G M) for the 3D dispersion."""
    inside = sphere(48)
    vx = np.where(np.arange(48) % 2, 2., -2.)
    snap = snapshot(np.where(inside, 1e3, 1.), (vx, 0., 0.))
    acc = np.where(inside, 1, -1)
    t = clump_quantities(snap, acc, 1, UNITS, half=True).loc[1]
    expected = 5.*(2e5)**2*t.radius*pc/(3.*G*t.mass*M_sun)
    assert t.alpha_vir == pytest.approx(expected, rel=0.01)
    paper = clump_quantities(snap, acc, 1, UNITS).loc[1]
    assert paper.alpha_vir == pytest.approx(0.5*t.alpha_vir)


def test_star_formation_is_integral_over_density():
    alpha, mach, epsilon, phi_x, phi_t, b = 2., 8., 0.015, 0.19, 2.04, 0.5
    var = np.log(1. + b**2*mach**2)
    s_crit = np.log(np.pi**2/5.*phi_x**2*alpha*mach**2)
    pdf = lambda s: np.exp(-(s + 0.5*var)**2/(2.*var))/np.sqrt(2.*np.pi*var)
    integral = quad(lambda s: epsilon/phi_t*np.exp(1.5*s)*pdf(s), s_crit, 30.)[0]
    assert sfr_per_freefall(alpha, mach) == pytest.approx(integral, rel=1e-6)


def test_small_clumps_and_gaps_in_numbers():
    acc = np.full((6, 6, 6), -1)
    acc[0, 0, :2], acc[2:4, 2:4, 2:4], acc[5] = 1, 3, 7
    t = clump_quantities(snapshot(np.ones(acc.shape)), acc, 5, UNITS)
    assert list(t.index) == [3, 7] and list(t.n_cell) == [8, 36]
    assert len(clump_quantities(snapshot(np.ones(acc.shape)), acc, 1000, UNITS)) == 0


def test_wrong_shape_is_reported():
    with pytest.raises(ValueError):
        clump_quantities(snapshot(np.ones((4, 4, 4))), np.ones((4, 4, 5), int))


def test_command_line_on_example(tmp_path):
    """Read PLUTO files and compare with values of the scripts used for the 2021 paper."""
    sys.path.insert(0, os.path.join(ROOT, "example"))
    from make_data import make_data
    make_data(tmp_path)
    subprocess.run([sys.executable, "-m", "clump_analysis", "-snapshot", "0", "-path", tmp_path,
                    "-min_cell", "200", "-fout", tmp_path/"out.csv"], cwd=ROOT, check=True)
    table = pd.read_csv(tmp_path/"out.csv").sort_values("mass", ascending=False)
    old = pd.read_csv(os.path.join(ROOT, "tests", "scripts_2021.csv"))
    assert len(table) == 95
    first = table.head(len(old)).reset_index(drop=True)
    for name in ("n_cell", "mass", "E_kin", "E_th", "sigma_v", "Mach_rms", "area", "R_cm"):
        np.testing.assert_allclose(first[name], old[name], rtol=1e-4, err_msg=name)
    np.testing.assert_allclose(first["E_grav"], old["E_grav"], rtol=0.04)
