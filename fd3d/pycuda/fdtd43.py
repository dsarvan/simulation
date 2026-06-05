#!/usr/bin/env python
# File: fdtd43.py
# Name: D.Saravanan
# Date: 30/01/2022

""" Simulation of a plane wave pulse striking a dielectric medium and implements
the discrete Fourier transform analysis """

import time
import numba
import numpy
import pycuda.autoinit
from pycuda import driver
from pycuda import gpuarray
from matplotlib import pyplot
from typing import NamedTuple
from mpl_toolkits.mplot3d import axes3d
from pycuda.compiler import SourceModule
from numpy import pi, exp, hypot, sqrt, sin, cos, arctan2

pyplot.style.use("classic")
pyplot.style.use("pyplot.mplstyle")

type F32Array = gpuarray.GPUArray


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
    axs.figure.savefig("fdtdsurface43.png", dpi=100)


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
    axs.figure.savefig("fdtdcontour43.png", dpi=100)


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
    axs.figure.savefig("fdtdamplitd43.png", dpi=100)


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


kernel = """
#define tdx (blockIdx.x*blockDim.x+threadIdx.x)
#define tdy (blockIdx.y*blockDim.y+threadIdx.y)
#define tdz (blockIdx.z*blockDim.z+threadIdx.z)
#define stx (blockDim.x*gridDim.x)
#define sty (blockDim.y*gridDim.y)
#define stz (blockDim.z*gridDim.z)


typedef struct {
    float *rpt;
    float *ipt;
    float *rin;
    float *iin;
} FTrans;


typedef struct {
    float *nax;
    float *nay;
    float *naz;
    float *nbx;
    float *nby;
    float *nbz;
} Medium;


typedef struct {
    float *fx1;
    float *fx2;
    float *fx3;
    float *fy1;
    float *fy2;
    float *fy3;
    float *fz1;
    float *fz2;
    float *fz3;
    float *gx1;
    float *gx2;
    float *gx3;
    float *gy1;
    float *gy2;
    float *gy3;
    float *gz1;
    float *gz2;
    float *gz3;
} PMLayer;


__device__
float gaussian(int ts, int t0, float sigma) {
    return expf(-0.5f*(ts - t0)/sigma*(ts - t0)/sigma);
}


__global__
void fourinc(int ts, int nf, int npml, float dt, float *freq, float *ezi, FTrans ft) {
    /* calculate the Fourier transform of input source */
    for (int n = 0; n < nf; n++) {
        ft.rin[n] += cosf(2*M_PI*freq[n]*dt*ts) * ezi[npml-1];
        ft.iin[n] -= sinf(2*M_PI*freq[n]*dt*ts) * ezi[npml-1];
    }
}


__global__
void fourier(int ts, int nf, int nx, int ny, int nz, float dt, float *freq, float *ez, FTrans ft) {
    /* calculate the Fourier transform of Ez field */
    const int sx = nx*ny, sy = ny*nz;
    for (int n = 0; n < nf; n++) {
        for (int i = tdy; i < nx; i += sty) {
            for (int j = tdx; j < ny; j += stx) {
                ft.rpt[n*sx+i*ny+j] += cosf(2*M_PI*freq[n]*dt*ts) * ez[i*sy+j*nz+nz/2];
                ft.ipt[n*sx+i*ny+j] -= sinf(2*M_PI*freq[n]*dt*ts) * ez[i*sy+j*nz+nz/2];
            }
        }
    }
}


__global__
void ezincnt(int ny, float *hxi, float *ezi) {
    /* calculate the incident Ez */
    for (int j = tdx+1; j < ny; j += stx) {
        ezi[j] += 0.5f * (hxi[j-1] - hxi[j]);
    }
}


__global__
void ezsrcnt(int ts, int ny, int npml, float *bc, float *ezi) {
    /* absorbing boundary conditions */
    ezi[0] = bc[0], bc[0] = bc[1], bc[1] = ezi[1];
    ezi[ny-1] = bc[3], bc[3] = bc[2], bc[2] = ezi[ny-2];
    /* put a Gaussian pulse at the low end */
    ezi[npml/2] = gaussian(ts, 20, 8.0f);
}


__global__
void dxfield(int nx, int ny, int nz, PMLayer pml, float *hy, float *hz, float *idx, float *dx) {
    /* calculate the electric flux density Dx */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = tdz+1; i < nx; i += stz) {
        for (int j = tdy+1; j < ny; j += sty) {
            for (int k = tdx+1; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                idx[n] += hz[n] - hz[n-sy] - hy[n] + hy[n-sz];
                dx[n] = pml.gy3[j] * pml.gz3[k] * dx[n] + pml.gy2[j] * pml.gz2[k] * (0.5f * (hz[n] - hz[n-sy] - hy[n] + hy[n-sz]) + pml.gx1[i] * idx[n]);
            }
        }
    }
}


__global__
void dyfield(int nx, int ny, int nz, PMLayer pml, float *hx, float *hz, float *idy, float *dy) {
    /* calculate the electric flux density Dy */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = tdz+1; i < nx; i += stz) {
        for (int j = tdy+1; j < ny; j += sty) {
            for (int k = tdx+1; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                idy[n] += hx[n] - hx[n-sz] - hz[n] + hz[n-sx];
                dy[n] = pml.gx3[i] * pml.gz3[k] * dy[n] + pml.gx2[i] * pml.gz2[k] * (0.5f * (hx[n] - hx[n-sz] - hz[n] + hz[n-sx]) + pml.gy1[j] * idy[n]);
            }
        }
    }
}


__global__
void dzfield(int nx, int ny, int nz, PMLayer pml, float *hx, float *hy, float *idz, float *dz) {
    /* calculate the electric flux density Dz */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = tdz+1; i < nx; i += stz) {
        for (int j = tdy+1; j < ny; j += sty) {
            for (int k = tdx+1; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                idz[n] += hy[n] - hy[n-sx] - hx[n] + hx[n-sy];
                dz[n] = pml.gx3[i] * pml.gy3[j] * dz[n] + pml.gx2[i] * pml.gy2[j] * (0.5f * (hy[n] - hy[n-sx] - hx[n] + hx[n-sy]) + pml.gz1[k] * idz[n]);
            }
        }
    }
}


__global__
void incntdy(int nx, int ny, int nz, int npml, float *hxi, float *dy) {
    /* incident Dy values */
    const int sx = ny*nz, sy = nz;
    for (int i = tdy+npml-1; i < nx-npml+1; i += sty) {
        for (int j = tdx+npml-1; j < ny-npml+1; j += stx) {
            dy[i*sx+j*sy+(npml-1)] -= 0.5f * hxi[j];
            dy[i*sx+j*sy+(nz-npml)] += 0.5f * hxi[j];
        }
    }
}


__global__
void incntdz(int nx, int ny, int nz, int npml, float *hxi, float *dz) {
    /* incident Dz values */
    const int sx = ny*nz, sy = nz;
    for (int i = tdy+npml-1; i < nx-npml+1; i += sty) {
        for (int k = tdx+npml-1; k < nz-npml+1; k += stx) {
            dz[i*sx+(npml-1)*sy+k] += 0.5f * hxi[npml-2];
            dz[i*sx+(ny-npml)*sy+k] -= 0.5f * hxi[ny-npml];
        }
    }
}


__global__
void exfield(int nx, int ny, int nz, Medium md, float *ix, float *dx, float *ex) {
    /* calculate the Ex field from Dx */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = tdz; i < nx; i += stz) {
        for (int j = tdy; j < ny; j += sty) {
            for (int k = tdx; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                ex[n] = md.nax[n] * (dx[n] - ix[n]);
                ix[n] += md.nbx[n] * ex[n];
            }
        }
    }
}


__global__
void eyfield(int nx, int ny, int nz, Medium md, float *iy, float *dy, float *ey) {
    /* calculate the Ey field from Dy */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = tdz; i < nx; i += stz) {
        for (int j = tdy; j < ny; j += sty) {
            for (int k = tdx; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                ey[n] = md.nay[n] * (dy[n] - iy[n]);
                iy[n] += md.nby[n] * ey[n];
            }
        }
    }
}


__global__
void ezfield(int nx, int ny, int nz, Medium md, float *iz, float *dz, float *ez) {
    /* calculate the Ez field from Dz */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = tdz; i < nx; i += stz) {
        for (int j = tdy; j < ny; j += sty) {
            for (int k = tdx; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                ez[n] = md.naz[n] * (dz[n] - iz[n]);
                iz[n] += md.nbz[n] * ez[n];
            }
        }
    }
}


__global__
void hxincnt(int ny, float *ezi, float *hxi) {
    /* calculate the incident Hx */
    for (int j = tdx; j < ny-1; j += stx) {
        hxi[j] += 0.5f * (ezi[j] - ezi[j+1]);
    }
}


__global__
void hxfield(int nx, int ny, int nz, PMLayer pml, float *ey, float *ez, float *ihx, float *hx) {
    /* calculate the Hx field */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = tdz; i < nx; i += stz) {
        for (int j = tdy; j < ny-1; j += sty) {
            for (int k = tdx; k < nz-1; k += stx) {
                int n = i*sx+j*sy+k*sz;
                ihx[n] += ey[n+sz] - ey[n] - ez[n+sy] + ez[n];
                hx[n] = pml.fy3[j] * pml.fz3[k] * hx[n] + pml.fy2[j] * pml.fz2[k] * (0.5f * (ey[n+sz] - ey[n] - ez[n+sy] + ez[n]) + pml.fx1[i] * ihx[n]);
            }
        }
    }
}


__global__
void hyfield(int nx, int ny, int nz, PMLayer pml, float *ex, float *ez, float *ihy, float *hy) {
    /* calculate the Hy field */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = tdz; i < nx-1; i += stz) {
        for (int j = tdy; j < ny; j += sty) {
            for (int k = tdx; k < nz-1; k += stx) {
                int n = i*sx+j*sy+k*sz;
                ihy[n] += ez[n+sx] - ez[n] - ex[n+sz] + ex[n];
                hy[n] = pml.fx3[i] * pml.fz3[k] * hy[n] + pml.fx2[i] * pml.fz2[k] * (0.5f * (ez[n+sx] - ez[n] - ex[n+sz] + ex[n]) + pml.fy1[j] * ihy[n]);
            }
        }
    }
}


__global__
void hzfield(int nx, int ny, int nz, PMLayer pml, float *ex, float *ey, float *ihz, float *hz) {
    /* calculate the Hz field */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = tdz; i < nx-1; i += stz) {
        for (int j = tdy; j < ny-1; j += sty) {
            for (int k = tdx; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                ihz[n] += ex[n+sy] - ex[n] - ey[n+sx] + ey[n];
                hz[n] = pml.fx3[i] * pml.fy3[j] * hz[n] + pml.fx2[i] * pml.fy2[j] * (0.5f * (ex[n+sy] - ex[n] - ey[n+sx] + ey[n]) + pml.fz1[k] * ihz[n]);
            }
        }
    }
}


__global__
void incnthx(int nx, int ny, int nz, int npml, float *ezi, float *hx) {
    /* incident Hx values */
    const int sx = ny*nz, sy = nz;
    for (int i = tdy+npml-1; i < nx-npml+1; i += sty) {
        for (int k = tdx+npml-1; k < nz-npml+1; k += stx) {
            hx[i*sx+(npml-2)*sy+k] += 0.5f * ezi[npml-1];
            hx[i*sx+(ny-npml)*sy+k] -= 0.5f * ezi[ny-npml];
        }
    }
}


__global__
void incnthy(int nx, int ny, int nz, int npml, float *ezi, float *hy) {
    /* incident Hy values */
    const int sx = ny*nz, sy = nz;
    for (int j = tdy+npml-1; j < ny-npml+1; j += sty) {
        for (int k = tdx+npml-1; k < nz-npml+1; k += stx) {
            hy[(npml-2)*sx+j*sy+k] -= 0.5f * ezi[j];
            hy[(nx-npml)*sx+j*sy+k] += 0.5f * ezi[j];
        }
    }
}
"""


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


def pmlparam(nx: int, ny: int, nz: int, npml: int):
    """ calculate the perfectly matched layer parameters """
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
    for n in range(0, npml):
        xm: float = 0.33*((npml-n)/npml)**3
        xn: float = 0.33*((npml-n-0.5)/npml)**3
        pml.fx1[n] = pml.fx1[nx-1-n] = pml.fy1[n] = pml.fy1[ny-1-n] = pml.fz1[n] = pml.fz1[nz-1-n] = xm
        pml.gx1[n] = pml.gx1[nx-1-n] = pml.gy1[n] = pml.gy1[ny-1-n] = pml.gz1[n] = pml.gz1[nz-1-n] = xn
        pml.fx2[n] = pml.fx2[nx-1-n] = pml.fy2[n] = pml.fy2[ny-1-n] = pml.fz2[n] = pml.fz2[nz-1-n] = 1/(1+xn)
        pml.gx2[n] = pml.gx2[nx-1-n] = pml.gy2[n] = pml.gy2[ny-1-n] = pml.gz2[n] = pml.gz2[nz-1-n] = 1/(1+xm)
        pml.fx3[n] = pml.fx3[nx-1-n] = pml.fy3[n] = pml.fy3[ny-1-n] = pml.fz3[n] = pml.fz3[nz-1-n] = (1-xn)/(1+xn)
        pml.gx3[n] = pml.gx3[nx-1-n] = pml.gy3[n] = pml.gy3[ny-1-n] = pml.gz3[n] = pml.gz3[nz-1-n] = (1-xm)/(1+xm)
    return pml


def main():

    nx = numpy.int32(256)  # number of grid points
    ny = numpy.int32(256)  # number of grid points
    nz = numpy.int32(256)  # number of grid points

    ns = numpy.int32(5000)  # number of time steps

    ezi = gpuarray.zeros(ny,numpy.float32)
    hxi = gpuarray.zeros(ny,numpy.float32)

    dx = gpuarray.zeros(nx*ny*nz,numpy.float32)
    dy = gpuarray.zeros(nx*ny*nz,numpy.float32)
    dz = gpuarray.zeros(nx*ny*nz,numpy.float32)
    ex = gpuarray.zeros(nx*ny*nz,numpy.float32)
    ey = gpuarray.zeros(nx*ny*nz,numpy.float32)
    ez = gpuarray.zeros(nx*ny*nz,numpy.float32)
    ix = gpuarray.zeros(nx*ny*nz,numpy.float32)
    iy = gpuarray.zeros(nx*ny*nz,numpy.float32)
    iz = gpuarray.zeros(nx*ny*nz,numpy.float32)
    hx = gpuarray.zeros(nx*ny*nz,numpy.float32)
    hy = gpuarray.zeros(nx*ny*nz,numpy.float32)
    hz = gpuarray.zeros(nx*ny*nz,numpy.float32)

    idx = gpuarray.zeros(nx*ny*nz,numpy.float32)
    idy = gpuarray.zeros(nx*ny*nz,numpy.float32)
    idz = gpuarray.zeros(nx*ny*nz,numpy.float32)
    ihx = gpuarray.zeros(nx*ny*nz,numpy.float32)
    ihy = gpuarray.zeros(nx*ny*nz,numpy.float32)
    ihz = gpuarray.zeros(nx*ny*nz,numpy.float32)

    bc = gpuarray.zeros(4,numpy.float32)

    npml = numpy.int32(8)  # pml thickness
    pml = PMLayer(*map(gpuarray.to_gpu,pmlparam(nx, ny, nz, npml)))

    ds = numpy.float32(0.01)  # spatial step (m)
    dt = numpy.float32(ds/6e8)  # time step (s)
    epsr = numpy.float32(30.0)  # relative permittivity
    sigma = numpy.float32(0.30)  # conductivity (S/m)
    radius = numpy.float32(0.10)  # sphere radius (m)
    rgrid = numpy.int32(round(radius/ds))  # radius in FDTD grid cell units
    md = Medium(*map(gpuarray.to_gpu,dielectric(nx, ny, nz, npml, rgrid, dt, epsr, sigma)))

    # frequency 50 MHz, 200 MHz, 500 MHz
    freq = gpuarray.to_gpu(numpy.array((50e6,200e6,500e6),numpy.float32))
    nf = numpy.int32(len(freq))  # number of frequencies

    ft = FTrans(
        rpt = gpuarray.zeros((nf,nx,ny),numpy.float32),
        ipt = gpuarray.zeros((nf,nx,ny),numpy.float32),
        rin = gpuarray.zeros(nf,numpy.float32),
        iin = gpuarray.zeros(nf,numpy.float32),
    )

    amplt = numpy.zeros((nf,ny),numpy.float32)
    phase = numpy.zeros((nf,ny),numpy.float32)

    blk0Dim = (1,1,1)
    grd0Dim = (1,1,1)

    blk1Dimx: int = 256
    grd1Dimx: int = int((ny+blk1Dimx-1)/blk1Dimx)

    blk1Dim = (blk1Dimx,1,1)
    grd1Dim = (grd1Dimx,1,1)

    blk2Dimx: int = 16
    blk2Dimy: int = 16
    grd2Dimx: int = int((ny+blk2Dimx-1)/blk2Dimx)
    grd2Dimy: int = int((nx+blk2Dimy-1)/blk2Dimy)

    blk2Dim = (blk2Dimx,blk2Dimy,1)
    grd2Dim = (grd2Dimx,grd2Dimy,1)

    blk3Dimx: int = 32
    blk3Dimy: int = 4
    blk3Dimz: int = 2
    grd3Dimx: int = int((nz+blk3Dimx-1)/blk3Dimx)
    grd3Dimy: int = int((ny+blk3Dimy-1)/blk3Dimy)
    grd3Dimz: int = int((nx+blk3Dimz-1)/blk3Dimz)

    blk3Dim = (blk3Dimx,blk3Dimy,blk3Dimz)
    grd3Dim = (grd3Dimx,grd3Dimy,grd3Dimz)

    srcmode = SourceModule(kernel,options=["-O3","-lineinfo","--use_fast_math"])
    fourinc = srcmode.get_function("fourinc")
    fourier = srcmode.get_function("fourier")
    ezincnt = srcmode.get_function("ezincnt")
    ezsrcnt = srcmode.get_function("ezsrcnt")
    dxfield = srcmode.get_function("dxfield")
    dyfield = srcmode.get_function("dyfield")
    dzfield = srcmode.get_function("dzfield")
    incntdy = srcmode.get_function("incntdy")
    incntdz = srcmode.get_function("incntdz")
    exfield = srcmode.get_function("exfield")
    eyfield = srcmode.get_function("eyfield")
    ezfield = srcmode.get_function("ezfield")
    hxincnt = srcmode.get_function("hxincnt")
    hxfield = srcmode.get_function("hxfield")
    hyfield = srcmode.get_function("hyfield")
    hzfield = srcmode.get_function("hzfield")
    incnthx = srcmode.get_function("incnthx")
    incnthy = srcmode.get_function("incnthy")

    stime = driver.Event()
    ntime = driver.Event()

    stime.record()

    for ts in map(numpy.int32,range(1,ns+1)):
        ezincnt(ny, hxi, ezi, block=blk1Dim, grid=grd1Dim)
        ezsrcnt(ts, ny, npml, bc, ezi, block=blk0Dim, grid=grd0Dim)
        dxfield(nx, ny, nz,*pml, hy, hz, idx, dx, block=blk3Dim, grid=grd3Dim)
        dyfield(nx, ny, nz,*pml, hx, hz, idy, dy, block=blk3Dim, grid=grd3Dim)
        dzfield(nx, ny, nz,*pml, hx, hy, idz, dz, block=blk3Dim, grid=grd3Dim)
        incntdy(nx, ny, nz, npml, hxi, dy, block=blk2Dim, grid=grd2Dim)
        incntdz(nx, ny, nz, npml, hxi, dz, block=blk2Dim, grid=grd2Dim)
        exfield(nx, ny, nz,*md, ix, dx, ex, block=blk3Dim, grid=grd3Dim)
        eyfield(nx, ny, nz,*md, iy, dy, ey, block=blk3Dim, grid=grd3Dim)
        ezfield(nx, ny, nz,*md, iz, dz, ez, block=blk3Dim, grid=grd3Dim)
        fourinc(ts, nf, npml, dt, freq, ezi,*ft, block=blk0Dim, grid=grd0Dim)
        fourier(ts, nf, nx, ny, nz, dt, freq, ez,*ft, block=blk2Dim, grid=grd2Dim)
        hxincnt(ny, ezi, hxi, block=blk1Dim, grid=grd1Dim)
        hxfield(nx, ny, nz,*pml, ey, ez, ihx, hx, block=blk3Dim, grid=grd3Dim)
        hyfield(nx, ny, nz,*pml, ex, ez, ihy, hy, block=blk3Dim, grid=grd3Dim)
        hzfield(nx, ny, nz,*pml, ex, ey, ihz, hz, block=blk3Dim, grid=grd3Dim)
        incnthx(nx, ny, nz, npml, ezi, hx, block=blk2Dim, grid=grd2Dim)
        incnthy(nx, ny, nz, npml, ezi, hy, block=blk2Dim, grid=grd2Dim)

    driver.Context.synchronize()

    # calculate the amplitude and phase at each frequency
    ft = FTrans(*map(gpuarray.GPUArray.get, ft))
    for n in range(0, nf):
        for j in range(npml-1, ny-npml+1):
            m = (n,j); k = (n,nx//2,j)
            amplt[m] = 1/hypot(ft.rin[n],ft.iin[n]) * hypot(ft.rpt[k],ft.ipt[k])
            phase[m] = arctan2(ft.ipt[k],ft.rpt[k]) - arctan2(ft.iin[n],ft.rin[n])

    ntime.record()
    ntime.synchronize()

    time = stime.time_till(ntime)*1e-3
    print(f"Total compute time on GPU: {time:.3f} s")

    N = nx//2*ny*nz+ny//2*nz+nz//2
    print(ez[N-nz//2:N-nz//2+50])
    print(amplt[2][0:ny-50])

    surfaceplot(ns, nx, ny, npml, epsr, md.naz.get()[:,:,nz//2], ez.get().reshape(nx,ny,nz)[:,:,nz//2])
    contourplot(ns, nx, ny, npml, epsr, md.naz.get()[:,:,nz//2], ez.get().reshape(nx,ny,nz)[:,:,nz//2])
    amplitudeplot(ns, ny, rgrid, epsr, sigma, freq.get()[2], amplt[2])


if __name__ == "__main__":
    main()
