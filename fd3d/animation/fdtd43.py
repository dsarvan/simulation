#!/usr/bin/env python
# File: fdtd43.py
# Name: D.Saravanan
# Date: 30/01/2022

""" Simulation of a plane wave pulse striking a frequency-dependent dielectric medium
and implements the discrete Fourier transform analysis """

import numba
import numpy
from matplotlib import pyplot
from typing import NamedTuple
from matplotlib import animation
from numpy.typing import NDArray
from mpl_toolkits.mplot3d import axes3d
from matplotlib.animation import FFMpegWriter
from numpy import pi, exp, hypot, sqrt, sin, cos, arctan2

pyplot.style.use("classic")
pyplot.style.use("pyplot.mplstyle")

type F64Array = NDArray[numpy.float64]


class FTrans(NamedTuple):
    rpt: F64Array
    ipt: F64Array
    rin: F64Array
    iin: F64Array


class Medium(NamedTuple):
    nax: F64Array
    nay: F64Array
    naz: F64Array
    nbx: F64Array
    nby: F64Array
    nbz: F64Array


class PMLayer(NamedTuple):
    fx1: F64Array
    fx2: F64Array
    fx3: F64Array
    fy1: F64Array
    fy2: F64Array
    fy3: F64Array
    fz1: F64Array
    fz2: F64Array
    fz3: F64Array
    gx1: F64Array
    gx2: F64Array
    gx3: F64Array
    gy1: F64Array
    gy2: F64Array
    gy3: F64Array
    gz1: F64Array
    gz2: F64Array
    gz3: F64Array


@numba.jit(nopython=True, fastmath=True)
def gaussian(ts: int, t0: int, sigma: float):
    return exp(-0.5*((ts - t0)/sigma)**2)


@numba.jit(nopython=True, fastmath=True)
def fourinc(ts: int, nf: int, npml: int, dt: float, freq: F64Array, ezi: F64Array, ft: FTrans):
    """ calculate the Fourier transform of input source """
    for n in range(0, nf):
        ft.rin[n] += cos(2*pi*freq[n]*dt*ts) * ezi[npml-1]
        ft.iin[n] -= sin(2*pi*freq[n]*dt*ts) * ezi[npml-1]


@numba.jit(nopython=True, fastmath=True)
def fourier(ts: int, nf: int, nx: int, ny: int, nz: int, dt: float, freq: F64Array, ez: F64Array, ft: FTrans):
    """ calculate the Fourier transform of Ez field """
    for n in range(0, nf):
        for i in range(0, nx):
            for j in range(0, ny):
                ft.rpt[n,i,j] += cos(2*pi*freq[n]*dt*ts) * ez[i,j,nz//2]
                ft.ipt[n,i,j] -= sin(2*pi*freq[n]*dt*ts) * ez[i,j,nz//2]


@numba.jit(nopython=True, fastmath=True)
def ezincnt(ny: int, hxi: F64Array, ezi: F64Array):
    """ calculate the incident Ez """
    for j in range(1, ny):
        ezi[j] += 0.5 * (hxi[j-1] - hxi[j])


@numba.jit(nopython=True, fastmath=True)
def ezsrcnt(ts: int, ny: int, npml: int, bc: F64Array, ezi: F64Array):
    # absorbing boundary conditions
    ezi[0], bc[0], bc[1] = bc[0], bc[1], ezi[1]
    ezi[ny-1], bc[3], bc[2] = bc[3], bc[2], ezi[ny-2]
    # put a Gaussian pulse at the low end
    ezi[npml//2] = gaussian(ts, 20, 8.0)


@numba.jit(nopython=True, fastmath=True)
def dxfield(nx: int, ny: int, nz: int, pml: PMLayer, hy: F64Array, hz: F64Array, idx: F64Array, dx: F64Array):
    """ calculate the electric flux density Dx """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                idx[i,j,k] += hz[i,j,k] - hz[i,j-1,k] - hy[i,j,k] + hy[i,j,k-1]
                dx[i,j,k] = pml.gy3[j] * pml.gz3[k] * dx[i,j,k] + pml.gy2[j] * pml.gz2[k] * (0.5 * (hz[i,j,k] - hz[i,j-1,k] - hy[i,j,k] + hy[i,j,k-1]) + pml.gx1[i] * idx[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def dyfield(nx: int, ny: int, nz: int, pml: PMLayer, hx: F64Array, hz: F64Array, idy: F64Array, dy: F64Array):
    """ calculate the electric flux density Dy """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                idy[i,j,k] += hx[i,j,k] - hx[i,j,k-1] - hz[i,j,k] + hz[i-1,j,k]
                dy[i,j,k] = pml.gx3[i] * pml.gz3[k] * dy[i,j,k] + pml.gx2[i] * pml.gz2[k] * (0.5 * (hx[i,j,k] - hx[i,j,k-1] - hz[i,j,k] + hz[i-1,j,k]) + pml.gy1[j] * idy[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def dzfield(nx: int, ny: int, nz: int, pml: PMLayer, hx: F64Array, hy: F64Array, idz: F64Array, dz: F64Array):
    """ calculate the electric flux density Dz """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                idz[i,j,k] += hy[i,j,k] - hy[i-1,j,k] - hx[i,j,k] + hx[i,j-1,k]
                dz[i,j,k] = pml.gx3[i] * pml.gy3[j] * dz[i,j,k] + pml.gx2[i] * pml.gy2[j] * (0.5 * (hy[i,j,k] - hy[i-1,j,k] - hx[i,j,k] + hx[i,j-1,k]) + pml.gz1[k] * idz[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def incntdy(nx: int, ny: int, nz: int, npml: int, hxi: F64Array, dy: F64Array):
    """ incident Dy values """
    for i in range(npml-1, nx-npml+1):
        for j in range(npml-1, ny-npml+1):
            dy[i,j,npml-1] -= 0.5 * hxi[j]
            dy[i,j,nz-npml] += 0.5 * hxi[j]


@numba.jit(nopython=True, fastmath=True)
def incntdz(nx: int, ny: int, nz: int, npml: int, hxi: F64Array, dz: F64Array):
    """ incident Dz values """
    for i in range(npml-1, nx-npml+1):
        for k in range(npml-1, nz-npml+1):
            dz[i,npml-1,k] += 0.5 * hxi[npml-2]
            dz[i,ny-npml,k] -= 0.5 * hxi[ny-npml]


@numba.jit(nopython=True, fastmath=True)
def exfield(nx: int, ny: int, nz: int, md: Medium, ix: F64Array, dx: F64Array, ex: F64Array):
    """ calculate the Ex field from Dx """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ex[i,j,k] = md.nax[i,j,k] * (dx[i,j,k] - ix[i,j,k])
                ix[i,j,k] += md.nbx[i,j,k] * ex[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def eyfield(nx: int, ny: int, nz: int, md: Medium, iy: F64Array, dy: F64Array, ey: F64Array):
    """ calculate the Ey field from Dy """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ey[i,j,k] = md.nay[i,j,k] * (dy[i,j,k] - iy[i,j,k])
                iy[i,j,k] += md.nby[i,j,k] * ey[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def ezfield(nx: int, ny: int, nz: int, md: Medium, iz: F64Array, dz: F64Array, ez: F64Array):
    """ calculate the Ez field from Dz """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ez[i,j,k] = md.naz[i,j,k] * (dz[i,j,k] - iz[i,j,k])
                iz[i,j,k] += md.nbz[i,j,k] * ez[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def hxincnt(ny: int, ezi: F64Array, hxi: F64Array):
    """ calculate the incident Hx """
    for j in range(0, ny-1):
        hxi[j] += 0.5 * (ezi[j] - ezi[j+1])


@numba.jit(nopython=True, fastmath=True)
def hxfield(nx: int, ny: int, nz: int, pml: PMLayer, ey: F64Array, ez: F64Array, ihx: F64Array, hx: F64Array):
    """ calculate the Hx field """
    for i in range(0, nx):
        for j in range(0, ny-1):
            for k in range(0, nz-1):
                ihx[i,j,k] += ey[i,j,k+1] - ey[i,j,k] - ez[i,j+1,k] + ez[i,j,k]
                hx[i,j,k] = pml.fy3[j] * pml.fz3[k] * hx[i,j,k] + pml.fy2[j] * pml.fz2[k] * (0.5 * (ey[i,j,k+1] - ey[i,j,k] - ez[i,j+1,k] + ez[i,j,k]) + pml.fx1[i] * ihx[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def hyfield(nx: int, ny: int, nz: int, pml: PMLayer, ex: F64Array, ez: F64Array, ihy: F64Array, hy: F64Array):
    """ calculate the Hy field """
    for i in range(0, nx-1):
        for j in range(0, ny):
            for k in range(0, nz-1):
                ihy[i,j,k] += ez[i+1,j,k] - ez[i,j,k] - ex[i,j,k+1] + ex[i,j,k]
                hy[i,j,k] = pml.fx3[i] * pml.fz3[k] * hy[i,j,k] + pml.fx2[i] * pml.fz2[k] * (0.5 * (ez[i+1,j,k] - ez[i,j,k] - ex[i,j,k+1] + ex[i,j,k]) + pml.fy1[j] * ihy[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def hzfield(nx: int, ny: int, nz: int, pml: PMLayer, ex: F64Array, ey: F64Array, ihz: F64Array, hz: F64Array):
    """ calculate the Hz field """
    for i in range(0, nx-1):
        for j in range(0, ny-1):
            for k in range(0, nz):
                ihz[i,j,k] += ex[i,j+1,k] - ex[i,j,k] - ey[i+1,j,k] + ey[i,j,k]
                hz[i,j,k] = pml.fx3[i] * pml.fy3[j] * hz[i,j,k] + pml.fx2[i] * pml.fy2[j] * (0.5 * (ex[i,j+1,k] - ex[i,j,k] - ey[i+1,j,k] + ey[i,j,k]) + pml.fz1[k] * ihz[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def incnthx(nx: int, ny: int, nz: int, npml: int, ezi: F64Array, hx: F64Array):
    """ incident Hx values """
    for i in range(npml-1, nx-npml+1):
        for k in range(npml-1, nz-npml+1):
            hx[i,npml-2,k] += 0.5 * ezi[npml-1]
            hx[i,ny-npml,k] -= 0.5 * ezi[ny-npml]


@numba.jit(nopython=True, fastmath=True)
def incnthy(nx: int, ny: int, nz: int, npml: int, ezi: F64Array, hy: F64Array):
    """ incident Hy values """
    for j in range(npml-1, ny-npml+1):
        for k in range(npml-1, nz-npml+1):
            hy[npml-2,j,k] -= 0.5 * ezi[j]
            hy[nx-npml,j,k] += 0.5 * ezi[j]


@numba.jit(nopython=True, fastmath=True)
def dielectric(nx: int, ny: int, nz: int, npml: int, rgrid: int, dt: float, epsr: float, sigma: float):
    md = Medium(
        nax = numpy.full((nx,ny,nz),1.0,numpy.float64),
        nay = numpy.full((nx,ny,nz),1.0,numpy.float64),
        naz = numpy.full((nx,ny,nz),1.0,numpy.float64),
        nbx = numpy.full((nx,ny,nz),0.0,numpy.float64),
        nby = numpy.full((nx,ny,nz),0.0,numpy.float64),
        nbz = numpy.full((nx,ny,nz),0.0,numpy.float64),
    )
    eps0: float = 8.854e-12  # vacuum permittivity (F/m)
    for i in range(npml, nx-npml):
        for j in range(npml, ny-npml):
            for k in range(npml, nz-npml):
                epsn: float = 1.0
                cond: float = 0.0
                for m in range(-1, 2):
                    for n in range(-1, 2):
                        x: float = nx/2-i-1/2
                        y: float = ny/2-j+m/3
                        z: float = nz/2-k+n/3
                        d: float = sqrt(x**2 + y**2 + z**2)
                        if d <= rgrid:
                            epsn += (epsr - 1)/9
                            cond += sigma/9
                md.nax[i,j,k] = 1/(epsn + cond*dt/eps0)
                md.nbx[i,j,k] = cond*dt/eps0
    for i in range(npml, nx-npml):
        for j in range(npml, ny-npml):
            for k in range(npml, nz-npml):
                epsn: float = 1.0
                cond: float = 0.0
                for m in range(-1, 2):
                    for n in range(-1, 2):
                        x: float = nx/2-i+m/3
                        y: float = ny/2-j-1/2
                        z: float = nz/2-k+n/3
                        d: float = sqrt(x**2 + y**2 + z**2)
                        if d <= rgrid:
                            epsn += (epsr - 1)/9
                            cond += sigma/9
                md.nay[i,j,k] = 1/(epsn + cond*dt/eps0)
                md.nby[i,j,k] = cond*dt/eps0
    for i in range(npml, nx-npml):
        for j in range(npml, ny-npml):
            for k in range(npml, nz-npml):
                epsn: float = 1.0
                cond: float = 0.0
                for m in range(-1, 2):
                    for n in range(-1, 2):
                        x: float = nx/2-i+m/3
                        y: float = ny/2-j+n/3
                        z: float = nz/2-k-1/2
                        d: float = sqrt(x**2 + y**2 + z**2)
                        if d <= rgrid:
                            epsn += (epsr - 1)/9
                            cond += sigma/9
                md.naz[i,j,k] = 1/(epsn + cond*dt/eps0)
                md.nbz[i,j,k] = cond*dt/eps0
    return md


def pmlparam(nx: int, ny: int, nz: int, npml: int, pml: PMLayer):
    """ calculate the perfectly matched layer parameters """
    for n in range(0, npml):
        xm: float = 0.33*((npml-n)/npml)**3
        xn: float = 0.33*((npml-n-0.5)/npml)**3
        pml.fx1[n] = pml.fx1[nx-1-n] = pml.fy1[n] = pml.fy1[ny-1-n] = pml.fz1[n] = pml.fz1[nz-1-n] = xm
        pml.gx1[n] = pml.gx1[nx-1-n] = pml.gy1[n] = pml.gy1[ny-1-n] = pml.gz1[n] = pml.gz1[nz-1-n] = xn
        pml.fx2[n] = pml.fx2[nx-1-n] = pml.fy2[n] = pml.fy2[ny-1-n] = pml.fz2[n] = pml.fz2[nz-1-n] = 1/(1+xn)
        pml.gx2[n] = pml.gx2[nx-1-n] = pml.gy2[n] = pml.gy2[ny-1-n] = pml.gz2[n] = pml.gz2[nz-1-n] = 1/(1+xm)
        pml.fx3[n] = pml.fx3[nx-1-n] = pml.fy3[n] = pml.fy3[ny-1-n] = pml.fz3[n] = pml.fz3[nz-1-n] = (1-xn)/(1+xn)
        pml.gx3[n] = pml.gx3[nx-1-n] = pml.gy3[n] = pml.gy3[ny-1-n] = pml.gz3[n] = pml.gz3[nz-1-n] = (1-xm)/(1+xm)


def main():

    nx: int = 140  # number of grid points
    ny: int = 140  # number of grid points
    nz: int = 140  # number of grid points

    ns: int = 600  # number of time steps

    ezi = numpy.zeros(ny,numpy.float64)
    hxi = numpy.zeros(ny,numpy.float64)

    dx = numpy.zeros((nx,ny,nz),numpy.float64)
    dy = numpy.zeros((nx,ny,nz),numpy.float64)
    dz = numpy.zeros((nx,ny,nz),numpy.float64)
    ex = numpy.zeros((nx,ny,nz),numpy.float64)
    ey = numpy.zeros((nx,ny,nz),numpy.float64)
    ez = numpy.zeros((nx,ny,nz),numpy.float64)
    ix = numpy.zeros((nx,ny,nz),numpy.float64)
    iy = numpy.zeros((nx,ny,nz),numpy.float64)
    iz = numpy.zeros((nx,ny,nz),numpy.float64)
    hx = numpy.zeros((nx,ny,nz),numpy.float64)
    hy = numpy.zeros((nx,ny,nz),numpy.float64)
    hz = numpy.zeros((nx,ny,nz),numpy.float64)

    idx = numpy.zeros((nx,ny,nz),numpy.float64)
    idy = numpy.zeros((nx,ny,nz),numpy.float64)
    idz = numpy.zeros((nx,ny,nz),numpy.float64)
    ihx = numpy.zeros((nx,ny,nz),numpy.float64)
    ihy = numpy.zeros((nx,ny,nz),numpy.float64)
    ihz = numpy.zeros((nx,ny,nz),numpy.float64)

    bc = numpy.zeros(4,numpy.float64)

    pml = PMLayer(
        fx1 = numpy.full(nx,0.0,numpy.float64),
        fx2 = numpy.full(nx,1.0,numpy.float64),
        fx3 = numpy.full(nx,1.0,numpy.float64),
        fy1 = numpy.full(ny,0.0,numpy.float64),
        fy2 = numpy.full(ny,1.0,numpy.float64),
        fy3 = numpy.full(ny,1.0,numpy.float64),
        fz1 = numpy.full(nz,0.0,numpy.float64),
        fz2 = numpy.full(nz,1.0,numpy.float64),
        fz3 = numpy.full(nz,1.0,numpy.float64),
        gx1 = numpy.full(nx,0.0,numpy.float64),
        gx2 = numpy.full(nx,1.0,numpy.float64),
        gx3 = numpy.full(nx,1.0,numpy.float64),
        gy1 = numpy.full(ny,0.0,numpy.float64),
        gy2 = numpy.full(ny,1.0,numpy.float64),
        gy3 = numpy.full(ny,1.0,numpy.float64),
        gz1 = numpy.full(nz,0.0,numpy.float64),
        gz2 = numpy.full(nz,1.0,numpy.float64),
        gz3 = numpy.full(nz,1.0,numpy.float64),
    )

    npml: int = 8  # pml thickness
    pmlparam(nx, ny, nz, npml, pml)

    ds: float = 0.01  # spatial step (m)
    dt: float = ds/6e8  # time step (s)
    epsr: float = 30.0  # relative permittivity
    sigma: float = 0.30  # conductivity (S/m)
    radius: float = 0.10  # sphere radius (m)
    rgrid: int = round(radius/ds)  # radius in FDTD grid cell units
    md: Medium = dielectric(nx, ny, nz, npml, rgrid, dt, epsr, sigma)

    # frequency 50 MHz, 200 MHz, 500 MHz
    freq = numpy.array((50e6,200e6,500e6),numpy.float64)
    nf: int = len(freq)  # number of frequencies

    ft = FTrans(
        rpt = numpy.zeros((nf,nx,ny),numpy.float64),
        ipt = numpy.zeros((nf,nx,ny),numpy.float64),
        rin = numpy.zeros(nf,numpy.float64),
        iin = numpy.zeros(nf,numpy.float64),
    )

    amplt = numpy.zeros((nf,ny),numpy.float64)
    phase = numpy.zeros((nf,ny),numpy.float64)

    # define the meta data for the movie
    data = {"title": "Simulation of a gaussian pulse from a dipole antenna"}
    args = ['-vcodec','libx264','-crf','17','-pix_fmt','yuv420p','-tune','animation']
    write0 = FFMpegWriter(fps=15, codec='h264', metadata=data, extra_args=args)
    write1 = FFMpegWriter(fps=15, codec='h264', metadata=data, extra_args=args)
    write2 = FFMpegWriter(fps=15, codec='h264', metadata=data, extra_args=args)

    # draw an empty plot, but preset the plot x-, y- and z- limits
    yv, xv = numpy.meshgrid(range(ny), range(nx))
    medium = ((1.0/md.naz-1)/max(float((1.0/md.naz-1).max()),1e-12))[:,:,nz//2]
    pmlmsk = ((xv < npml) | (xv >= nx-npml) | (yv < npml) | (yv >= ny-npml))

    ax0 = pyplot.figure().add_subplot(projection="3d")
    ax0.figure.suptitle("FDTD simulation of plane wave striking dielectric material")
    axsurf = ax0.plot_surface(xv, yv, ez[:,:,nz//2], rstride=1, cstride=1, cmap="coolwarm",
                               vmin=-1e-12, vmax=1e-12, alpha=0.9, linewidth=10/nx)
    ax0.contourf(xv, yv, medium, levels=[0.5,1.5], offset=0, colors="y", alpha=0.7)
    ax0.contourf(xv, yv, pmlmsk, levels=[0.5,1.5], offset=0, colors="k", alpha=0.4)
    astime = ax0.text2D(0.1, 0.7, "", transform=ax0.transAxes)
    ax0.set(xlim=(0, nx), ylim=(0, ny), zlim=(0, 1))
    ax0.set(xlabel=r"$x\;(cm)$", ylabel=r"$y\;(cm)$", zlabel=r"$E_z\;(V/m)$")
    ax0.zaxis.set_rotate_label(False); ax0.view_init(elev=20.0, azim=45)
    ax0.figure.subplots_adjust(bottom=0.1, hspace=0.45)

    ax1 = pyplot.figure(figsize=(8,6)).add_subplot()
    ax1.figure.suptitle("FDTD simulation of plane wave striking dielectric material")
    axcont = ax1.imshow(ez[:,:,nz//2].T, cmap="coolwarm", vmin=-1e-12, vmax=1e-12, origin="lower",
                         extent=[-0.5,nx-0.5,-0.5,ny-0.5], alpha=0.9, aspect="equal")
    ax1.contourf(xv, yv, medium, levels=[0.5,1.5], colors="y", alpha=0.7)
    ax1.contourf(xv, yv, pmlmsk, levels=[0.5,1.5], colors="k", alpha=0.4)
    ax1.set(xlim=(0, nx-1), ylim=(0, ny-1), aspect="equal")
    ax1.set(xlabel=r"$x\;(cm)$", ylabel=r"$y\;(cm)$")
    ax1.figure.subplots_adjust(bottom=0.2, hspace=0.45)

    ax2 = pyplot.figure(figsize=(8,6)).add_subplot()
    ax2.figure.suptitle("The discrete Fourier transform with plane wave as its source")
    axline, = ax2.plot(range(-ny//2,ny//2), amplt[2], color="k", linewidth=1.0)
    ax2.set(xlim=(-rgrid+1, rgrid-1), ylim=(0.0, 1.0))
    ax2.set(xlabel=r"$z\;(cm)$", ylabel=r"$Amplitude$")
    ax2.set(xticks=[-rgrid+1, -rgrid/2, 0, rgrid/2, rgrid-1])
    axtime = ax2.text(0.02, 0.95, "", transform=ax2.transAxes)
    axepsr = ax2.text(0.90, 0.95, "", transform=ax2.transAxes)
    axfreq = ax2.text(0.02, 0.90, "", transform=ax2.transAxes)
    axsigm = ax2.text(0.86, 0.90, "", transform=ax2.transAxes)
    ax2.figure.subplots_adjust(bottom=0.2, hspace=0.45)

    with write0.saving(ax0.figure, "fdtdsurface43.mp4", dpi=300),\
         write1.saving(ax1.figure, "fdtdcontour43.mp4", dpi=300),\
         write2.saving(ax2.figure, "fdtdamplitd43.mp4", dpi=300):
        for ts in map(int,range(1,ns+1)):
            ezincnt(ny, hxi, ezi)
            ezsrcnt(ts, ny, npml, bc, ezi)
            dxfield(nx, ny, nz, pml, hy, hz, idx, dx)
            dyfield(nx, ny, nz, pml, hx, hz, idy, dy)
            dzfield(nx, ny, nz, pml, hx, hy, idz, dz)
            incntdy(nx, ny, nz, npml, hxi, dy)
            incntdz(nx, ny, nz, npml, hxi, dz)
            exfield(nx, ny, nz, md, ix, dx, ex)
            eyfield(nx, ny, nz, md, iy, dy, ey)
            ezfield(nx, ny, nz, md, iz, dz, ez)
            fourinc(ts, nf, npml, dt, freq, ezi, ft)
            fourier(ts, nf, nx, ny, nz, dt, freq, ez, ft)
            hxincnt(ny, ezi, hxi)
            hxfield(nx, ny, nz, pml, ey, ez, ihx, hx)
            hyfield(nx, ny, nz, pml, ex, ez, ihy, hy)
            hzfield(nx, ny, nz, pml, ex, ey, ihz, hz)
            incnthx(nx, ny, nz, npml, ezi, hx)
            incnthy(nx, ny, nz, npml, ezi, hy)

            ezmax = max(float(abs(ez[:,:,nz//2]).max()),1e-12)

            # calculate the amplitude and phase at each frequency
            for n in range(0, nf):
                for j in range(npml-1, ny-npml+1):
                    m = (n,j); k = (n,nx//2,j)
                    amplt[m] = 1/hypot(ft.rin[n],ft.iin[n]) * hypot(ft.rpt[k],ft.ipt[k])
                    phase[m] = arctan2(ft.ipt[k],ft.rpt[k]) - arctan2(ft.iin[n],ft.rin[n])

            axsurf.remove()
            axsurf = ax0.plot_surface(
                    xv, yv, ez[:,:,nz//2],
                    rstride=1, cstride=1,
                    cmap="coolwarm",
                    vmin=-ezmax, vmax=ezmax,
                    alpha=0.9, linewidth=10/nx,
            )
            astime.set_text(rf"$T$ = {ts}")
            write0.grab_frame()

            axcont.set_array(ez[:,:,nz//2].T)
            axcont.set_clim(-ezmax, ezmax)
            write1.grab_frame()

            axline.set_ydata(amplt[2])
            axtime.set_text(rf"$T$ = {ts}")
            axepsr.set_text(rf"$\epsilon_r$ = {epsr}")
            axfreq.set_text(rf"$F$ = {freq[2]/1e6:g} $MHz$")
            axsigm.set_text(rf"$\sigma$ = {sigma} $S/m$")
            write2.grab_frame()

    pyplot.close(ax0.figure)
    pyplot.close(ax1.figure)
    pyplot.close(ax2.figure)


if __name__ == "__main__":
    main()
