#!/usr/bin/env python
# File: fdtd41.py
# Name: D.Saravanan
# Date: 28/01/2022

""" Simulation of a gaussian pulse from a dipole antenna in free space """

import numba
import numpy
from numpy import abs, exp
from matplotlib import pyplot
from typing import NamedTuple
from numpy.typing import NDArray
from matplotlib import animation
import mpl_toolkits.mplot3d.axes3d

pyplot.style.use("classic")
pyplot.style.use("pyplot.mplstyle")

type F64Array = NDArray[numpy.float64]


class Medium(NamedTuple):
    nax: F64Array
    nay: F64Array
    naz: F64Array


@numba.jit(nopython=True, fastmath=True)
def gaussian(ts: int, t0: int, sigma: float):
    return exp(-0.5*((ts - t0)/sigma)**2)


@numba.jit(nopython=True, fastmath=True)
def dxfield(nx: int, ny: int, nz: int, hy: F64Array, hz: F64Array, dx: F64Array):
    """ calculate the electric flux density Dx """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                dx[i,j,k] += 0.5 * (hz[i,j,k] - hz[i,j-1,k] - hy[i,j,k] + hy[i,j,k-1])


@numba.jit(nopython=True, fastmath=True)
def dyfield(nx: int, ny: int, nz: int, hx: F64Array, hz: F64Array, dy: F64Array):
    """ calculate the electric flux density Dy """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                dy[i,j,k] += 0.5 * (hx[i,j,k] - hx[i,j,k-1] - hz[i,j,k] + hz[i-1,j,k])


@numba.jit(nopython=True, fastmath=True)
def dzfield(nx: int, ny: int, nz: int, hx: F64Array, hy: F64Array, dz: F64Array):
    """ calculate the electric flux density Dz """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                dz[i,j,k] += 0.5 * (hy[i,j,k] - hy[i-1,j,k] - hx[i,j,k] + hx[i,j-1,k])


@numba.jit(nopython=True, fastmath=True)
def dzsrcnt(ts: int, nx: int, ny: int, nz: int, dz: F64Array):
    # put a Gaussian pulse in the middle
    dz[nx//2,ny//2,nz//2] = gaussian(ts, 20, 6.0)


@numba.jit(nopython=True, fastmath=True)
def exfield(nx: int, ny: int, nz: int, md: Medium, dx: F64Array, ex: F64Array):
    """ calculate the Ex field from Dx """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ex[i,j,k] = md.nax[i,j,k] * dx[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def eyfield(nx: int, ny: int, nz: int, md: Medium, dy: F64Array, ey: F64Array):
    """ calculate the Ey field from Dy """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ey[i,j,k] = md.nay[i,j,k] * dy[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def ezfield(nx: int, ny: int, nz: int, md: Medium, dz: F64Array, ez: F64Array):
    """ calculate the Ez field from Dz """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ez[i,j,k] = md.naz[i,j,k] * dz[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def hxfield(nx: int, ny: int, nz: int, ey: F64Array, ez: F64Array, hx: F64Array):
    """ calculate the Hx field """
    for i in range(0, nx):
        for j in range(0, ny-1):
            for k in range(0, nz-1):
                hx[i,j,k] += 0.5 * (ey[i,j,k+1] - ey[i,j,k] - ez[i,j+1,k] + ez[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def hyfield(nx: int, ny: int, nz: int, ex: F64Array, ez: F64Array, hy: F64Array):
    """ calculate the Hy field """
    for i in range(0, nx-1):
        for j in range(0, ny):
            for k in range(0, nz-1):
                hy[i,j,k] += 0.5 * (ez[i+1,j,k] - ez[i,j,k] - ex[i,j,k+1] + ex[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def hzfield(nx: int, ny: int, nz: int, ex: F64Array, ey: F64Array, hz: F64Array):
    """ calculate the Hz field """
    for i in range(0, nx-1):
        for j in range(0, ny-1):
            for k in range(0, nz):
                hz[i,j,k] += 0.5 * (ex[i,j+1,k] - ex[i,j,k] - ey[i+1,j,k] + ey[i,j,k])


def main():

    nx: int = 100  # number of grid points
    ny: int = 100  # number of grid points
    nz: int = 100  # number of grid points

    ns: int = 250  # number of time steps

    dx = numpy.zeros((nx,ny,nz),numpy.float64)
    dy = numpy.zeros((nx,ny,nz),numpy.float64)
    dz = numpy.zeros((nx,ny,nz),numpy.float64)
    ex = numpy.zeros((nx,ny,nz),numpy.float64)
    ey = numpy.zeros((nx,ny,nz),numpy.float64)
    ez = numpy.zeros((nx,ny,nz),numpy.float64)
    hx = numpy.zeros((nx,ny,nz),numpy.float64)
    hy = numpy.zeros((nx,ny,nz),numpy.float64)
    hz = numpy.zeros((nx,ny,nz),numpy.float64)

    md = Medium(
        nax = numpy.ones((nx,ny,nz),numpy.float64),
        nay = numpy.ones((nx,ny,nz),numpy.float64),
        naz = numpy.ones((nx,ny,nz),numpy.float64),
    )

    # specify the dipole
    md.naz[nx//2,ny//2,nz//2-10:nz//2+10] = 0.0
    md.naz[nx//2,ny//2,nz//2] = 1.0

    # define the meta data for the movie
    fwriter = animation.writers["ffmpeg"]
    data = {"title": "Simulation of a gaussian pulse from a dipole antenna"}
    args = ['-vcodec','libx264','-crf','17','-pix_fmt','yuv420p','-tune','animation']
    writer0 = fwriter(fps=15, codec='h264', metadata=data, extra_args=args)
    writer1 = fwriter(fps=15, codec='h264', metadata=data, extra_args=args)

    # draw an empty plot, but preset the plot x-, y- and z- limits
    fig0, axs0 = pyplot.subplots(subplot_kw={"projection":"3d"})
    fig1, axs1 = pyplot.subplots(figsize=(4,4), subplot_kw=None)
    fig0.suptitle(r"FDTD simulation of a pulse from a dipole antenna in free space")
    fig1.suptitle(r"FDTD simulation of a pulse from a dipole antenna in free space")

    yv, xv = numpy.meshgrid(range(ny), range(nx))

    axsurf = axs0.plot_surface(xv, yv, ez[:,:,nz//2], rstride=1, cstride=1, cmap="gray",
                               vmin=-1e-12, vmax=1e-12, linewidth=10/nx)
    astime = axs0.text2D(0.1, 0.7, "", transform=axs0.transAxes)
    axs0.set(xlim=(0, nx), ylim=(0, ny), zlim=(0, 0.05))
    axs0.set(xlabel=r"$x\;(cm)$", ylabel=r"$y\;(cm)$", zlabel=r"$E_z\;(V/m)$")
    axs0.zaxis.set_rotate_label(False); axs0.view_init(elev=20.0, azim=45)
    fig0.subplots_adjust(bottom=0.1, hspace=0.45)

    axcont = axs1.imshow(ez[:,:,nz//2].T, cmap="gray", vmin=-1e-12, vmax=1e-12,
                   origin="lower", extent=[0,nx-1,0,ny-1], aspect="equal")
    axs1.set(xlim=(0, nx-1), ylim=(0, ny-1), aspect="equal")
    axs1.set(xlabel=r"$x\;(cm)$", ylabel=r"$y\;(cm)$")
    fig1.subplots_adjust(bottom=0.2, hspace=0.45)

    with writer0.saving(fig0, "fdtdsurface41.mp4", 300),\
         writer1.saving(fig1, "fdtdcontour41.mp4", 300):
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

            ezmax = max(float(abs(ez[:,:,nz//2]).max()),1e-12)

            axsurf.remove()
            axsurf = axs0.plot_surface(
                    xv, yv, ez[:,:,nz//2],
                    rstride=1, cstride=1,
                    cmap="gray", vmin=-ezmax,
                    vmax=ezmax, linewidth=10/nx
            )
            astime.set_text(rf"$T$ = {ts}")
            writer0.grab_frame()

            axcont.set_array(ez[:,:,nz//2].T)
            axcont.set_clim(-ezmax, ezmax)
            writer1.grab_frame()

    pyplot.close(fig0)
    pyplot.close(fig1)


if __name__ == "__main__":
    main()
