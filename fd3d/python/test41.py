#!/usr/bin/env python
# File: test41.py
# Name: D.Saravanan
# Date: 28/01/2022

""" Simulation of a gaussian pulse from a dipole antenna in free space """

import time
import numba
import numpy
from numpy import abs, exp
from matplotlib import pyplot
from typing import NamedTuple
from numpy.typing import NDArray

pyplot.style.use("classic")
pyplot.style.use("pyplot.mplstyle")

type F32Array = NDArray[numpy.float32]


def surfaceplot(ns: int, nx: int, ny: int, ez: F64Array):
    fig, axs = pyplot.subplots(subplot_kw={"projection":"3d"})
    fig.suptitle(r"FDTD simulation of a pulse in free space")
    ezmax = max(float(abs(ez).max()),1e-12)
    yv, xv = numpy.meshgrid(range(ny), range(nx))
    axs.plot_surface(xv, yv, ez, rstride=1, cstride=1, cmap="gray",
                          vmin=-ezmax, vmax=ezmax, linewidth=10/nx)
    axs.text2D(0.1, 0.7, rf"$T$ = {ns}", transform=axs.transAxes)
    axs.set(xlim=(0, nx), ylim=(0, ny), zlim=(0, 0.05))
    axs.set(xlabel=r"$x\;(cm)$", ylabel=r"$y\;(cm)$", zlabel=r"$E_z\;(V/m)$")
    axs.zaxis.set_rotate_label(False); axs.view_init(elev=20.0, azim=45)
    fig.subplots_adjust(bottom=0.1, hspace=0.45)
    fig.savefig("testsurface41.png", dpi=100)


def contourplot(ns: int, nx: int, ny: int, ez: F64Array):
    fig, axs = pyplot.subplots(figsize=(4,4), subplot_kw=None)
    fig.suptitle(r"FDTD simulation of a pulse in free space")
    ezmax = max(float(abs(ez).max()),1e-12)
    yv, xv = numpy.meshgrid(range(ny), range(nx))
    axs.imshow(ez.T, cmap="gray", vmin=-ezmax, vmax=ezmax,
         origin="lower", extent=[0,nx-1,0,ny-1], aspect="equal")
    axs.set(xlim=(0, nx-1), ylim=(0, ny-1), aspect="equal")
    axs.set(xlabel=r"$x\;(cm)$", ylabel=r"$y\;(cm)$")
    fig.subplots_adjust(bottom=0.2, hspace=0.45)
    fig.savefig("testcontour41.png", dpi=100)


class Medium(NamedTuple):
    nax: F32Array
    nay: F32Array
    naz: F32Array


@numba.jit(nopython=True, fastmath=True)
def gaussian(ts: int, t0: int, sigma: float):
    return exp(-0.5*((ts - t0)/sigma)**2)


@numba.jit(nopython=True, fastmath=True)
def dxfield(nx: int, ny: int, nz: int, hy: F32Array, hz: F32Array, dx: F32Array):
    """ calculate the electric flux density Dx """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                dx[i,j,k] += 0.5 * (hz[i,j,k] - hz[i,j-1,k] - hy[i,j,k] + hy[i,j,k-1])


@numba.jit(nopython=True, fastmath=True)
def dyfield(nx: int, ny: int, nz: int, hx: F32Array, hz: F32Array, dy: F32Array):
    """ calculate the electric flux density Dy """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                dy[i,j,k] += 0.5 * (hx[i,j,k] - hx[i,j,k-1] - hz[i,j,k] + hz[i-1,j,k])


@numba.jit(nopython=True, fastmath=True)
def dzfield(nx: int, ny: int, nz: int, hx: F32Array, hy: F32Array, dz: F32Array):
    """ calculate the electric flux density Dz """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                dz[i,j,k] += 0.5 * (hy[i,j,k] - hy[i-1,j,k] - hx[i,j,k] + hx[i,j-1,k])


@numba.jit(nopython=True, fastmath=True)
def dzsrcnt(ts: int, nx: int, ny: int, nz: int, dz: F32Array):
    # put a Gaussian pulse in the middle
    dz[nx//2,ny//2,nz//2] = gaussian(ts, 20, 6.0)


@numba.jit(nopython=True, fastmath=True)
def exfield(nx: int, ny: int, nz: int, md: Medium, dx: F32Array, ex: F32Array):
    """ calculate the Ex field from Dx """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ex[i,j,k] = md.nax[i,j,k] * dx[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def eyfield(nx: int, ny: int, nz: int, md: Medium, dy: F32Array, ey: F32Array):
    """ calculate the Ey field from Dy """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ey[i,j,k] = md.nay[i,j,k] * dy[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def ezfield(nx: int, ny: int, nz: int, md: Medium, dz: F32Array, ez: F32Array):
    """ calculate the Ez field from Dz """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ez[i,j,k] = md.naz[i,j,k] * dz[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def hxfield(nx: int, ny: int, nz: int, ey: F32Array, ez: F32Array, hx: F32Array):
    """ calculate the Hx field """
    for i in range(0, nx):
        for j in range(0, ny-1):
            for k in range(0, nz-1):
                hx[i,j,k] += 0.5 * (ey[i,j,k+1] - ey[i,j,k] - ez[i,j+1,k] + ez[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def hyfield(nx: int, ny: int, nz: int, ex: F32Array, ez: F32Array, hy: F32Array):
    """ calculate the Hy field """
    for i in range(0, nx-1):
        for j in range(0, ny):
            for k in range(0, nz-1):
                hy[i,j,k] += 0.5 * (ez[i+1,j,k] - ez[i,j,k] - ex[i,j,k+1] + ex[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def hzfield(nx: int, ny: int, nz: int, ex: F32Array, ey: F32Array, hz: F32Array):
    """ calculate the Hz field """
    for i in range(0, nx-1):
        for j in range(0, ny-1):
            for k in range(0, nz):
                hz[i,j,k] += 0.5 * (ex[i,j+1,k] - ex[i,j,k] - ey[i+1,j,k] + ey[i,j,k])


def main():

    nx: int = 256  # number of grid points
    ny: int = 256  # number of grid points
    nz: int = 256  # number of grid points

    ns: int = 5000  # number of time steps

    dx = numpy.zeros((nx,ny,nz),numpy.float32)
    dy = numpy.zeros((nx,ny,nz),numpy.float32)
    dz = numpy.zeros((nx,ny,nz),numpy.float32)
    ex = numpy.zeros((nx,ny,nz),numpy.float32)
    ey = numpy.zeros((nx,ny,nz),numpy.float32)
    ez = numpy.zeros((nx,ny,nz),numpy.float32)
    hx = numpy.zeros((nx,ny,nz),numpy.float32)
    hy = numpy.zeros((nx,ny,nz),numpy.float32)
    hz = numpy.zeros((nx,ny,nz),numpy.float32)

    md = Medium(
        nax = numpy.ones((nx,ny,nz),numpy.float32),
        nay = numpy.ones((nx,ny,nz),numpy.float32),
        naz = numpy.ones((nx,ny,nz),numpy.float32),
    )

    # specify the dipole
    md.naz[nx//2,ny//2,nz//2-10:nz//2+10] = 0.0
    md.naz[nx//2,ny//2,nz//2] = 1.0

    stime = time.perf_counter()

    for ts in map(int,range(1,ns+1)):
        dxfield(nx, ny, nz, hy, hz, dx)
        dyfield(nx, ny, nz, hx, hz, dy)
        dzfield(nx, ny, nz, hx, hy, dz)
        dzsrcnt(ts, nx, ny, nz, dz)
        exfield(nx, ny, nz, md, dx, ex)
        eyfield(nx, ny, nz, md, dy, ey)
        ezfield(nx, ny, nz, md, dz, ez)
        hxfield(nx, ny, nz, ey, ez, hx)
        hyfield(nx, ny, nz, ex, ez, hy)
        hzfield(nx, ny, nz, ex, ey, hz)

    ntime = time.perf_counter()
    print(f"Total compute time on CPU: {ntime - stime:.3f} s")

    print(ez[nx//2,ny//2,0:50])
    surfaceplot(ns, nx, ny, ez[:,:,nz//2])
    contourplot(ns, nx, ny, ez[:,:,nz//2])


if __name__ == "__main__":
    main()
