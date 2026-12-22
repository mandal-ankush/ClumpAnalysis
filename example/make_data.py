"""Write a synthetic turbulent cloud complex as a PLUTO snapshot in example/data.

The clump numbers in clumps.npz were found with ParallelClumpFind. To find them again:

    python3 make_data.py path/to/ClumpFind
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N    = 96            # cells along each axis
L    = 0.6           # box size [kpc]


def random_field(slope, seed):
    """Random field with power spectrum k^slope, mean 0 and dispersion 1."""
    k1 = np.fft.fftfreq(N)*N
    kz, ky, kx = np.meshgrid(k1, k1, np.arange(N//2+1), indexing="ij")
    k = np.sqrt(kx**2 + ky**2 + kz**2)
    k[0, 0, 0] = np.inf
    noise = np.random.RandomState(seed).normal(size=(N, N, N))
    field = np.fft.irfftn(np.fft.rfftn(noise)*np.where(k < N/4, k**(slope/2), 0.), (N, N, N))
    return (field - field.mean())/field.std()


def make_data(path, clumpfind=None):
    os.makedirs(path, exist_ok=True)
    rho = 20.*np.exp(1.3*random_field(-3.7, 1))                          # [cm^-3]
    vel = [40e5/2.99792e10*random_field(-4., s) for s in (2, 3, 4)]      # 40 km/s, in units of c
    T   = 1e3
    prs = rho*1.38e-16*T/(0.6165*1.6605e-24*2.99792e10**2)
    np.array([rho, *vel, prs], "<f4").tofile(os.path.join(path, "data.0000.flt"))

    with open(os.path.join(path, "flt.out"), "w") as f:
        f.write("0 0.0 1.0 0 single_file little rho vx1 vx2 vx3 prs\n")
    faces = np.linspace(-L/2, L/2, N+1)
    with open(os.path.join(path, "grid.out"), "w") as f:
        f.write("# GEOMETRY:   CARTESIAN\n")
        for _ in range(3):
            f.write(f"{N}\n")
            f.writelines(f" {i+1}   {faces[i]:.12e}    {faces[i+1]:.12e}\n" for i in range(N))

    if clumpfind:
        subprocess.run([os.path.abspath(clumpfind), "-nx", str(N), "-ny", str(N), "-nz", str(N),
                        "-nvar", "5", "-snapshot", "0", "-dens_th", "100"], cwd=path, check=True)
        acc = np.fromfile(os.path.join(path, "acc.0000.int"), "<i4").reshape(N, N, N)
        np.savez_compressed(os.path.join(HERE, "clumps.npz"), acc=acc.astype("i2"))
    else:
        acc = np.load(os.path.join(HERE, "clumps.npz"))["acc"]
        acc.astype("<i4").tofile(os.path.join(path, "acc.0000.int"))


if __name__ == "__main__":
    make_data(os.path.join(HERE, "data"), *sys.argv[1:2])
