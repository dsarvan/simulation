#!/usr/bin/env python
# File: test43.py
# Name: D.Saravanan
# Date: 30/01/2022

""" Simulation of a plane wave pulse striking a dielectric medium and implements
the discrete Fourier transform analysis """

import time
import numba
import numpy
from matplotlib import pyplot
from typing import NamedTuple
from numpy.typing import NDArray
from mpl_toolkits.mplot3d import axes3d
from numpy import pi, exp, hypot, sqrt, sin, cos, arctan2

pyplot.style.use("classic")
pyplot.style.use("pyplot.mplstyle")

type F32Array = NDArray[numpy.float32]


def surfaceplot(ns: int, nx: int, ny: int, npml: int, epsr: float, naz: F32Array, ez: F32Array):
    axs = pyplot.figure().add_subplot(projection="3d")
    axs.figure.suptitle("FDTD simulation of plane wave striking dielectric material")
    ezmax = max(float(numpy.abs(ez).max()),1e-12)
    yv, xv = numpy.meshgrid(range(ny), range(nx))
    medium = (1.0/naz-1)/max(float((1.0/naz-1).max()),1e-12)
    pmlmsk = ((xv < npml)|(xv >= nx-npml)|(yv < npml)|(yv >= ny-npml))
    axs.plot_surface(xv, yv, ez, rstride=1, cstride=1, cmap="coolwarm",
                     vmin=-ezmax, vmax=ezmax, alpha=0.9, linewidth=10/nx)
    axs.contourf(xv, yv, medium, levels=[0.5,1.5], offset=0, colors="y", alpha=0.7)
    axs.contourf(xv, yv, pmlmsk, levels=[0.5,1.5], offset=0, colors="k", alpha=0.4)
    axs.text2D(0.1, 0.7, rf"$T$ = {ns}", transform=axs.transAxes)
    axs.set(xlim=(0, nx), ylim=(0, ny), zlim=(0, 1))
    axs.set(xlabel=r"$x\;(cm)$", ylabel=r"$y\;(cm)$", zlabel=r"$E_z\;(V/m)$")
    axs.zaxis.set_rotate_label(False); axs.view_init(elev=20.0, azim=45)
    axs.figure.subplots_adjust(bottom=0.1, hspace=0.45)
    axs.figure.savefig("testsurface43.png", dpi=100)


def contourplot(ns: int, nx: int, ny: int, npml: int, epsr: float, naz: F32Array, ez: F32Array):
    axs = pyplot.figure(figsize=(8,6)).add_subplot()
    axs.figure.suptitle("FDTD simulation of plane wave striking dielectric material")
    ezmax = max(float(numpy.abs(ez).max()),1e-12)
    yv, xv = numpy.meshgrid(range(ny), range(nx))
    medium = (1.0/naz-1)/max(float((1.0/naz-1).max()),1e-12)
    pmlmsk = ((xv < npml)|(xv >= nx-npml)|(yv < npml)|(yv >= ny-npml))
    axs.imshow(ez.T, cmap="coolwarm", vmin=-ezmax, vmax=ezmax, origin="lower",
               extent=[-0.5,nx-0.5,-0.5,ny-0.5], alpha=0.9, aspect="equal")
    axs.contourf(xv, yv, medium, levels=[0.5,1.5], colors="y", alpha=0.7)
    axs.contourf(xv, yv, pmlmsk, levels=[0.5,1.5], colors="k", alpha=0.4)
    axs.set(xlim=(0, nx-1), ylim=(0, ny-1), aspect="equal")
    axs.set(xlabel=r"$x\;(cm)$", ylabel=r"$y\;(cm)$")
    axs.figure.subplots_adjust(bottom=0.2, hspace=0.45)
    axs.figure.savefig("testcontour43.png", dpi=100)


def amplitudeplot(ns: int, ny: int, rgrid: int, epsr: float, sigma: float, freq: float, amplt: F32Array):
    axs = pyplot.figure(figsize=(8,6)).add_subplot()
    axs.figure.suptitle("The discrete Fourier transform with plane wave as its source")
    axs.plot(range(-ny//2, ny//2), amplt, color="k", linewidth=1.0)
    axs.set(xlim=(-rgrid+1, rgrid-1), ylim=(0.0, 1.0))
    axs.set(xlabel=r"$y\;(cm)$", ylabel=r"$Amplitude$")
    axs.set(xticks=[-rgrid+1, -rgrid/2, 0, rgrid/2, rgrid-1])
    axs.text(0.02, 0.95, rf"$T$ = {ns}", transform=axs.transAxes)
    axs.text(0.90, 0.95, rf"$\epsilon_r$ = {epsr}", transform=axs.transAxes)
    axs.text(0.02, 0.90, rf"$F$ = {freq/1e6:g} $MHz$", transform=axs.transAxes)
    axs.text(0.87, 0.90, rf"$\sigma$ = {sigma} $S/m$", transform=axs.transAxes)
    axs.figure.subplots_adjust(bottom=0.2, hspace=0.45)
    axs.figure.savefig("testamplitd43.png", dpi=100)


class FTrans(NamedTuple):
    rpt: F32Array
    ipt: F32Array
    rin: F32Array
    iin: F32Array


class Medium(NamedTuple):
    nax: F32Array
    nay: F32Array
    naz: F32Array
    nbx: F32Array
    nby: F32Array
    nbz: F32Array


class PMLayer(NamedTuple):
    fx1: F32Array
    fx2: F32Array
    fx3: F32Array
    fy1: F32Array
    fy2: F32Array
    fy3: F32Array
    fz1: F32Array
    fz2: F32Array
    fz3: F32Array
    gx1: F32Array
    gx2: F32Array
    gx3: F32Array
    gy1: F32Array
    gy2: F32Array
    gy3: F32Array
    gz1: F32Array
    gz2: F32Array
    gz3: F32Array


@numba.jit(nopython=True, fastmath=True)
def gaussian(ts: int, t0: int, sigma: float):
    return exp(-0.5*((ts - t0)/sigma)**2)


@numba.jit(nopython=True, fastmath=True)
def fourinc(ts: int, nf: int, npml: int, dt: float, freq: F32Array, ezi: F32Array, ft: FTrans):
    """ calculate the Fourier transform of input source """
    for n in range(0, nf):
        ft.rin[n] += cos(2*pi*freq[n]*dt*ts) * ezi[npml-1]
        ft.iin[n] -= sin(2*pi*freq[n]*dt*ts) * ezi[npml-1]


@numba.jit(nopython=True, fastmath=True)
def fourier(ts: int, nf: int, nx: int, ny: int, nz: int, dt: float, freq: F32Array, ez: F32Array, ft: FTrans):
    """ calculate the Fourier transform of Ez field """
    for n in range(0, nf):
        for i in range(0, nx):
            for j in range(0, ny):
                ft.rpt[n,i,j] += cos(2*pi*freq[n]*dt*ts) * ez[i,j,nz//2]
                ft.ipt[n,i,j] -= sin(2*pi*freq[n]*dt*ts) * ez[i,j,nz//2]


@numba.jit(nopython=True, fastmath=True)
def ezincnt(ny: int, hxi: F32Array, ezi: F32Array):
    """ calculate the incident Ez """
    for j in range(1, ny):
        ezi[j] += 0.5 * (hxi[j-1] - hxi[j])


@numba.jit(nopython=True, fastmath=True)
def ezsrcnt(ts: int, ny: int, npml: int, bc: F32Array, ezi: F32Array):
    # absorbing boundary conditions
    ezi[0], bc[0], bc[1] = bc[0], bc[1], ezi[1]
    ezi[ny-1], bc[3], bc[2] = bc[3], bc[2], ezi[ny-2]
    # put a Gaussian pulse at the low end
    ezi[npml//2] = gaussian(ts, 20, 8.0)


@numba.jit(nopython=True, fastmath=True)
def dxfield(nx: int, ny: int, nz: int, pml: PMLayer, hy: F32Array, hz: F32Array, idx: F32Array, dx: F32Array):
    """ calculate the electric flux density Dx """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                idx[i,j,k] += hz[i,j,k] - hz[i,j-1,k] - hy[i,j,k] + hy[i,j,k-1]
                dx[i,j,k] = pml.gy3[j] * pml.gz3[k] * dx[i,j,k] + pml.gy2[j] * pml.gz2[k] * (0.5 * (hz[i,j,k] - hz[i,j-1,k] - hy[i,j,k] + hy[i,j,k-1]) + pml.gx1[i] * idx[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def dyfield(nx: int, ny: int, nz: int, pml: PMLayer, hx: F32Array, hz: F32Array, idy: F32Array, dy: F32Array):
    """ calculate the electric flux density Dy """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                idy[i,j,k] += hx[i,j,k] - hx[i,j,k-1] - hz[i,j,k] + hz[i-1,j,k]
                dy[i,j,k] = pml.gx3[i] * pml.gz3[k] * dy[i,j,k] + pml.gx2[i] * pml.gz2[k] * (0.5 * (hx[i,j,k] - hx[i,j,k-1] - hz[i,j,k] + hz[i-1,j,k]) + pml.gy1[j] * idy[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def dzfield(nx: int, ny: int, nz: int, pml: PMLayer, hx: F32Array, hy: F32Array, idz: F32Array, dz: F32Array):
    """ calculate the electric flux density Dz """
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(1, nz):
                idz[i,j,k] += hy[i,j,k] - hy[i-1,j,k] - hx[i,j,k] + hx[i,j-1,k]
                dz[i,j,k] = pml.gx3[i] * pml.gy3[j] * dz[i,j,k] + pml.gx2[i] * pml.gy2[j] * (0.5 * (hy[i,j,k] - hy[i-1,j,k] - hx[i,j,k] + hx[i,j-1,k]) + pml.gz1[k] * idz[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def incntdy(nx: int, ny: int, nz: int, npml: int, hxi: F32Array, dy: F32Array):
    """ incident Dy values """
    for i in range(npml-1, nx-npml+1):
        for j in range(npml-1, ny-npml+1):
            dy[i,j,npml-1] -= 0.5 * hxi[j]
            dy[i,j,nz-npml] += 0.5 * hxi[j]


@numba.jit(nopython=True, fastmath=True)
def incntdz(nx: int, ny: int, nz: int, npml: int, hxi: F32Array, dz: F32Array):
    """ incident Dz values """
    for i in range(npml-1, nx-npml+1):
        for k in range(npml-1, nz-npml+1):
            dz[i,npml-1,k] += 0.5 * hxi[npml-2]
            dz[i,ny-npml,k] -= 0.5 * hxi[ny-npml]


@numba.jit(nopython=True, fastmath=True)
def exfield(nx: int, ny: int, nz: int, md: Medium, ix: F32Array, dx: F32Array, ex: F32Array):
    """ calculate the Ex field from Dx """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ex[i,j,k] = md.nax[i,j,k] * (dx[i,j,k] - ix[i,j,k])
                ix[i,j,k] += md.nbx[i,j,k] * ex[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def eyfield(nx: int, ny: int, nz: int, md: Medium, iy: F32Array, dy: F32Array, ey: F32Array):
    """ calculate the Ey field from Dy """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ey[i,j,k] = md.nay[i,j,k] * (dy[i,j,k] - iy[i,j,k])
                iy[i,j,k] += md.nby[i,j,k] * ey[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def ezfield(nx: int, ny: int, nz: int, md: Medium, iz: F32Array, dz: F32Array, ez: F32Array):
    """ calculate the Ez field from Dz """
    for i in range(0, nx):
        for j in range(0, ny):
            for k in range(0, nz):
                ez[i,j,k] = md.naz[i,j,k] * (dz[i,j,k] - iz[i,j,k])
                iz[i,j,k] += md.nbz[i,j,k] * ez[i,j,k]


@numba.jit(nopython=True, fastmath=True)
def hxincnt(ny: int, ezi: F32Array, hxi: F32Array):
    """ calculate the incident Hx """
    for j in range(0, ny-1):
        hxi[j] += 0.5 * (ezi[j] - ezi[j+1])


@numba.jit(nopython=True, fastmath=True)
def hxfield(nx: int, ny: int, nz: int, pml: PMLayer, ey: F32Array, ez: F32Array, ihx: F32Array, hx: F32Array):
    """ calculate the Hx field """
    for i in range(0, nx):
        for j in range(0, ny-1):
            for k in range(0, nz-1):
                ihx[i,j,k] += ey[i,j,k+1] - ey[i,j,k] - ez[i,j+1,k] + ez[i,j,k]
                hx[i,j,k] = pml.fy3[j] * pml.fz3[k] * hx[i,j,k] + pml.fy2[j] * pml.fz2[k] * (0.5 * (ey[i,j,k+1] - ey[i,j,k] - ez[i,j+1,k] + ez[i,j,k]) + pml.fx1[i] * ihx[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def hyfield(nx: int, ny: int, nz: int, pml: PMLayer, ex: F32Array, ez: F32Array, ihy: F32Array, hy: F32Array):
    """ calculate the Hy field """
    for i in range(0, nx-1):
        for j in range(0, ny):
            for k in range(0, nz-1):
                ihy[i,j,k] += ez[i+1,j,k] - ez[i,j,k] - ex[i,j,k+1] + ex[i,j,k]
                hy[i,j,k] = pml.fx3[i] * pml.fz3[k] * hy[i,j,k] + pml.fx2[i] * pml.fz2[k] * (0.5 * (ez[i+1,j,k] - ez[i,j,k] - ex[i,j,k+1] + ex[i,j,k]) + pml.fy1[j] * ihy[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def hzfield(nx: int, ny: int, nz: int, pml: PMLayer, ex: F32Array, ey: F32Array, ihz: F32Array, hz: F32Array):
    """ calculate the Hz field """
    for i in range(0, nx-1):
        for j in range(0, ny-1):
            for k in range(0, nz):
                ihz[i,j,k] += ex[i,j+1,k] - ex[i,j,k] - ey[i+1,j,k] + ey[i,j,k]
                hz[i,j,k] = pml.fx3[i] * pml.fy3[j] * hz[i,j,k] + pml.fx2[i] * pml.fy2[j] * (0.5 * (ex[i,j+1,k] - ex[i,j,k] - ey[i+1,j,k] + ey[i,j,k]) + pml.fz1[k] * ihz[i,j,k])


@numba.jit(nopython=True, fastmath=True)
def incnthx(nx: int, ny: int, nz: int, npml: int, ezi: F32Array, hx: F32Array):
    """ incident Hx values """
    for i in range(npml-1, nx-npml+1):
        for k in range(npml-1, nz-npml+1):
            hx[i,npml-2,k] += 0.5 * ezi[npml-1]
            hx[i,ny-npml,k] -= 0.5 * ezi[ny-npml]


@numba.jit(nopython=True, fastmath=True)
def incnthy(nx: int, ny: int, nz: int, npml: int, ezi: F32Array, hy: F32Array):
    """ incident Hy values """
    for j in range(npml-1, ny-npml+1):
        for k in range(npml-1, nz-npml+1):
            hy[npml-2,j,k] -= 0.5 * ezi[j]
            hy[nx-npml,j,k] += 0.5 * ezi[j]


@numba.jit(nopython=True, fastmath=True)
def dielectric(nx: int, ny: int, nz: int, npml: int, rgrid: int, dt: float, epsr: float, sigma: float):
    md = Medium(
        nax = numpy.full((nx,ny,nz),1.0,numpy.float32),
        nay = numpy.full((nx,ny,nz),1.0,numpy.float32),
        naz = numpy.full((nx,ny,nz),1.0,numpy.float32),
        nbx = numpy.full((nx,ny,nz),0.0,numpy.float32),
        nby = numpy.full((nx,ny,nz),0.0,numpy.float32),
        nbz = numpy.full((nx,ny,nz),0.0,numpy.float32),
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
    """ perfectly matched layer parameters """
    for n in range(0, npml):
        xm: float = 0.33*((npml-n)/npml)**3
        xn: float = 0.33*((npml-n-0.5)/npml)**3
        pml.fx1[n] = pml.fx1[nx-2-n] = pml.fy1[n] = pml.fy1[ny-2-n] = pml.fz1[n] = pml.fz1[nz-2-n] = xn
        pml.gx1[n] = pml.gx1[nx-1-n] = pml.gy1[n] = pml.gy1[ny-1-n] = pml.gz1[n] = pml.gz1[nz-1-n] = xm
        pml.fx2[n] = pml.fx2[nx-2-n] = pml.fy2[n] = pml.fy2[ny-2-n] = pml.fz2[n] = pml.fz2[nz-2-n] = 1/(1+xn)
        pml.gx2[n] = pml.gx2[nx-1-n] = pml.gy2[n] = pml.gy2[ny-1-n] = pml.gz2[n] = pml.gz2[nz-1-n] = 1/(1+xm)
        pml.fx3[n] = pml.fx3[nx-2-n] = pml.fy3[n] = pml.fy3[ny-2-n] = pml.fz3[n] = pml.fz3[nz-2-n] = (1-xn)/(1+xn)
        pml.gx3[n] = pml.gx3[nx-1-n] = pml.gy3[n] = pml.gy3[ny-1-n] = pml.gz3[n] = pml.gz3[nz-1-n] = (1-xm)/(1+xm)
    return pml


def main():

    nx: int = 256  # number of grid points
    ny: int = 256  # number of grid points
    nz: int = 256  # number of grid points

    ns: int = 1500  # number of time steps

    ezi = numpy.zeros(ny,numpy.float32)
    hxi = numpy.zeros(ny,numpy.float32)

    dx = numpy.zeros((nx,ny,nz),numpy.float32)
    dy = numpy.zeros((nx,ny,nz),numpy.float32)
    dz = numpy.zeros((nx,ny,nz),numpy.float32)
    ex = numpy.zeros((nx,ny,nz),numpy.float32)
    ey = numpy.zeros((nx,ny,nz),numpy.float32)
    ez = numpy.zeros((nx,ny,nz),numpy.float32)
    ix = numpy.zeros((nx,ny,nz),numpy.float32)
    iy = numpy.zeros((nx,ny,nz),numpy.float32)
    iz = numpy.zeros((nx,ny,nz),numpy.float32)
    hx = numpy.zeros((nx,ny,nz),numpy.float32)
    hy = numpy.zeros((nx,ny,nz),numpy.float32)
    hz = numpy.zeros((nx,ny,nz),numpy.float32)

    idx = numpy.zeros((nx,ny,nz),numpy.float32)
    idy = numpy.zeros((nx,ny,nz),numpy.float32)
    idz = numpy.zeros((nx,ny,nz),numpy.float32)
    ihx = numpy.zeros((nx,ny,nz),numpy.float32)
    ihy = numpy.zeros((nx,ny,nz),numpy.float32)
    ihz = numpy.zeros((nx,ny,nz),numpy.float32)

    bc = numpy.zeros(4,numpy.float32)

    pml = PMLayer(
        fx1 = numpy.full(nx,0.0,numpy.float32),
        fx2 = numpy.full(nx,1.0,numpy.float32),
        fx3 = numpy.full(nx,1.0,numpy.float32),
        fy1 = numpy.full(ny,0.0,numpy.float32),
        fy2 = numpy.full(ny,1.0,numpy.float32),
        fy3 = numpy.full(ny,1.0,numpy.float32),
        fz1 = numpy.full(nz,0.0,numpy.float32),
        fz2 = numpy.full(nz,1.0,numpy.float32),
        fz3 = numpy.full(nz,1.0,numpy.float32),
        gx1 = numpy.full(nx,0.0,numpy.float32),
        gx2 = numpy.full(nx,1.0,numpy.float32),
        gx3 = numpy.full(nx,1.0,numpy.float32),
        gy1 = numpy.full(ny,0.0,numpy.float32),
        gy2 = numpy.full(ny,1.0,numpy.float32),
        gy3 = numpy.full(ny,1.0,numpy.float32),
        gz1 = numpy.full(nz,0.0,numpy.float32),
        gz2 = numpy.full(nz,1.0,numpy.float32),
        gz3 = numpy.full(nz,1.0,numpy.float32),
    )

    npml: int = 80  # pml thickness
    pmlparam(nx, ny, nz, npml, pml)

    ds: float = 0.01  # spatial step (m)
    dt: float = ds/6e8  # time step (s)
    epsr: float = 30.0  # relative permittivity
    sigma: float = 0.30  # conductivity (S/m)
    radius: float = 0.10  # sphere radius (m)
    rgrid: int = round(radius/ds)  # radius in FDTD grid cell units
    md: Medium = dielectric(nx, ny, nz, npml, rgrid, dt, epsr, sigma)

    # frequency 50 MHz, 200 MHz, 500 MHz
    freq = numpy.array((50e6,200e6,500e6),numpy.float32)
    nf: int = len(freq)  # number of frequencies

    ft = FTrans(
        rpt = numpy.zeros((nf,nx,ny),numpy.float32),
        ipt = numpy.zeros((nf,nx,ny),numpy.float32),
        rin = numpy.zeros(nf,numpy.float32),
        iin = numpy.zeros(nf,numpy.float32),
    )

    amplt = numpy.zeros((nf,ny),numpy.float32)
    phase = numpy.zeros((nf,ny),numpy.float32)

    stime = time.perf_counter()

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

    # calculate the amplitude and phase at each frequency
    for n in range(0, nf):
        for j in range(npml-1, ny-npml+1):
            m = (n,j); k = (n,nx//2,j)
            amplt[m] = 1/hypot(ft.rin[n],ft.iin[n]) * hypot(ft.rpt[k],ft.ipt[k])
            phase[m] = arctan2(ft.ipt[k],ft.rpt[k]) - arctan2(ft.iin[n],ft.rin[n])

    ntime = time.perf_counter()
    print(f"Total compute time on CPU: {ntime - stime:.3f} s")

    print(ez[nx//2,ny//2,0:50])
    print(amplt[2,0:ny-50])

    surfaceplot(ns, nx, ny, npml, epsr, md.naz[:,:,nz//2], ez[:,:,nz//2])
    contourplot(ns, nx, ny, npml, epsr, md.naz[:,:,nz//2], ez[:,:,nz//2])
    amplitudeplot(ns, ny, rgrid, epsr, sigma, freq[2], amplt[2])


if __name__ == "__main__":
    main()
