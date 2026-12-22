# ClumpAnalysis

[![tests](https://github.com/mandal-ankush/ClumpAnalysis/actions/workflows/test.yml/badge.svg)](https://github.com/mandal-ankush/ClumpAnalysis/actions/workflows/test.yml)

Measures the physical properties of dense gas clumps in 3D simulations and estimates how fast
they form stars. Written in Python with NumPy, SciPy and pandas.

![Clumps in a synthetic cloud complex, their virial parameters and star formation](example/clumps.png)

It analyzes the clumps found by
[ParallelClumpFind](https://github.com/mandal-ankush/ParallelClumpFind). The method is that of
[Mandal et al. 2021](https://doi.org/10.1093/mnras/stab2822), who used it to study how jets from
black holes change the star formation of a galaxy.

## Quick start

```bash
pip install -e .[test,example]
python -m pytest                           # takes a few seconds
jupyter notebook example/example.ipynb     # makes the figure above from synthetic data
```

On your own data, in the folder with the PLUTO output (`data.NNNN.flt`, `flt.out`, `grid.out`)
and the clump numbers (`acc.NNNN.int`):

```bash
python -m clump_analysis -snapshot 0 -min_cell 1000     # writes clumps.0000.csv
```

Or in Python, with NumPy arrays from any simulation code on a uniform Cartesian grid:

```python
from clump_analysis import Snapshot, Units, clump_quantities

snap  = Snapshot(x, y, z, rho, vx, vy, vz, prs)       # arrays ordered [z, y, x]
table = clump_quantities(snap, acc, min_cell=1000, units=Units(rho_norm, len_norm, vel_norm))
```

The default units are those of the 2021 paper: density in particles per cm³, length in kpc and
velocity in units of the speed of light.

## Output

One row per clump:

| Column | Meaning | Unit |
|---|---|---|
| `n_cell` | number of cells | |
| `mass` | mass | solar masses |
| `n_mean` | mean number density | cm⁻³ |
| `radius` | radius of a sphere with the same volume | pc |
| `area` | projected area on the xy plane | pc² |
| `R_cm` | distance of the center of mass from the z axis | code units |
| `T_mean` | mass-weighted temperature | K |
| `sigma_v` | mass-weighted 3D velocity dispersion | km/s |
| `Mach_mean`, `Mach_rms` | `sigma_v` over the mean or rms sound speed | |
| `E_kin`, `E_grav`, `E_th` | turbulent, gravitational and thermal energy | erg |
| `alpha_vir` | virial parameter, 2 E_kin / \|E_grav\| | |
| `t_ff` | freefall time at the mean density | years |
| `SFR_ff` | fraction of the mass that forms stars per freefall time | |
| `SFR` | star formation rate | solar masses per year |

## How it works

- **Gravity.** The gravitational energy is a sum over all pairs of cells in a clump. It is a
  convolution, so FFTs compute it quickly, on a grid doubled in size so that the clump does not
  feel its periodic images.
- **Star formation.** Turbulence spreads the gas density into a lognormal distribution. The part
  above a critical density collapses
  ([Federrath & Klessen 2012](https://doi.org/10.1088/0004-637X/761/2/156)).

**Definition of the gravitational energy:** as in the 2021 paper, E_grav = Σ Φ M, summed over the
cells of a clump, and the efficiency `epsilon` = 0.015 was calibrated with it. Some studies use
½ Σ Φ M, which doubles the virial parameter; `clump_quantities(..., half=True)` gives this version.

## Tests

The tests compare the code with exact results: the energy of point masses and of a uniform
sphere, the virial parameter of a sphere, and the integral over the density distribution. One
test compares the clumps of the example with the original scripts of the paper.

This version replaces those scripts, which used Python loops and an iterative Poisson solver in
C. For the 95 clumps of the example (96³ cells, laptop with an Intel Core Ultra 7 258V), the
analysis takes 0.3 s instead of 24 s.

## License

MIT License, see `LICENSE`.
