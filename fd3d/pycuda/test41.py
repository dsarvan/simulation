#!/usr/bin/env python
# File: test41.py
# Name: D.Saravanan
# Date: 28/01/2022

""" Simulation of a gaussian pulse from a dipole antenna in free space """

import numpy
import pycuda.autoinit
from pycuda import driver
from pycuda import gpuarray
from matplotlib import pyplot
from typing import NamedTuple
import mpl_toolkits.mplot3d.axes3d
from pycuda.compiler import SourceModule

pyplot.style.use("classic")
pyplot.style.use("pyplot.mplstyle")

type F32Array = gpuarray.GPUArray


class Medium(NamedTuple):
    nax: F32Array
    nay: F32Array
    naz: F32Array


kernel = """
#define idx (blockIdx.x*blockDim.x+threadIdx.x)
#define idy (blockIdx.y*blockDim.y+threadIdx.y)
#define idz (blockIdx.z*blockDim.z+threadIdx.z)
#define stx (blockDim.x*gridDim.x)
#define sty (blockDim.y*gridDim.y)
#define stz (blockDim.z*gridDim.z)


typedef struct {
    float *nax;
    float *nay;
    float *naz;
} Medium;


__device__
float gaussian(int ts, int t0, float sigma) {
    return exp(-0.5f*(ts - t0)/sigma*(ts - t0)/sigma);
}


__global__
void dxfield(int nx, int ny, int nz, float *hy, float *hz, float *dx) {
    /* calculate the electric flux density Dx */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = idz+1; i < nx; i += stz) {
        for (int j = idy+1; j < ny; j += sty) {
            for (int k = idx+1; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                dx[n] += 0.5f * (hz[n] - hz[n-sy] - hy[n] + hy[n-sz]);
            }
        }
    }
}


__global__
void dyfield(int nx, int ny, int nz, float *hx, float *hz, float *dy) {
    /* calculate the electric flux density Dy */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = idz+1; i < nx; i += stz) {
        for (int j = idy+1; j < ny; j += sty) {
            for (int k = idx+1; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                dy[n] += 0.5f * (hx[n] - hx[n-sz] - hz[n] + hz[n-sx]);
            }
        }
    }
}


__global__
void dzfield(int ts, int nx, int ny, int nz, float *hx, float *hy, float *dz) {
    /* calculate the electric flux density Dz */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = idz+1; i < nx; i += stz) {
        for (int j = idy+1; j < ny; j += sty) {
            for (int k = idx+1; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                dz[n] += 0.5f * (hy[n] - hy[n-sx] - hx[n] + hx[n-sy]);
            }
        }
    }
    /* put a Gaussian pulse in the middle */
    if (idz == nx/2 && idy == ny/2 && idx == nz/2)
        dz[nx/2*sx+ny/2*sy+nz/2*sz] = gaussian(ts, 20, 6.0f);
}


__global__
void exfield(int nx, int ny, int nz, Medium md, float *dx, float *ex) {
    /* calculate the Ex field from Dx */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = idz; i < nx; i += stz) {
        for (int j = idy; j < ny; j += sty) {
            for (int k = idx; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                ex[n] = md.nax[n] * dx[n];
            }
        }
    }
}


__global__
void eyfield(int nx, int ny, int nz, Medium md, float *dy, float *ey) {
    /* calculate the Ey field from Dy */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = idz; i < nx; i += stz) {
        for (int j = idy; j < ny; j += sty) {
            for (int k = idx; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                ey[n] = md.nay[n] * dy[n];
            }
        }
    }
}


__global__
void ezfield(int nx, int ny, int nz, Medium md, float *dz, float *ez) {
    /* calculate the Ez field from Dz */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = idz; i < nx; i += stz) {
        for (int j = idy; j < ny; j += sty) {
            for (int k = idx; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                ez[n] = md.naz[n] * dz[n];
            }
        }
    }
}


__global__
void hxfield(int nx, int ny, int nz, float *ey, float *ez, float *hx) {
    /* calculate the Hx field */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = idz; i < nx; i += stz) {
        for (int j = idy; j < ny-1; j += sty) {
            for (int k = idx; k < nz-1; k += stx) {
                int n = i*sx+j*sy+k*sz;
                hx[n] += 0.5f * (ey[n+sz] - ey[n] - ez[n+sy] + ez[n]);
            }
        }
    }
}


__global__
void hyfield(int nx, int ny, int nz, float *ex, float *ez, float *hy) {
    /* calculate the Hy field */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = idz; i < nx-1; i += stz) {
        for (int j = idy; j < ny; j += sty) {
            for (int k = idx; k < nz-1; k += stx) {
                int n = i*sx+j*sy+k*sz;
                hy[n] += 0.5f * (ez[n+sx] - ez[n] - ex[n+sz] + ex[n]);
            }
        }
    }
}


__global__
void hzfield(int nx, int ny, int nz, float *ex, float *ey, float *hz) {
    /* calculate the Hz field */
    const int sx = ny*nz, sy = nz, sz = 1;
    for (int i = idz; i < nx-1; i += stz) {
        for (int j = idy; j < ny-1; j += sty) {
            for (int k = idx; k < nz; k += stx) {
                int n = i*sx+j*sy+k*sz;
                hz[n] += 0.5f * (ex[n+sy] - ex[n] - ey[n+sx] + ey[n]);
            }
        }
    }
}
"""


def main():

    nx = numpy.int32(256)  # number of grid points
    ny = numpy.int32(256)  # number of grid points
    nz = numpy.int32(256)  # number of grid points

    ns = numpy.int32(5000)  # number of time steps

    dx = gpuarray.zeros(nx*ny*nz,numpy.float32)
    dy = gpuarray.zeros(nx*ny*nz,numpy.float32)
    dz = gpuarray.zeros(nx*ny*nz,numpy.float32)
    ex = gpuarray.zeros(nx*ny*nz,numpy.float32)
    ey = gpuarray.zeros(nx*ny*nz,numpy.float32)
    ez = gpuarray.zeros(nx*ny*nz,numpy.float32)
    hx = gpuarray.zeros(nx*ny*nz,numpy.float32)
    hy = gpuarray.zeros(nx*ny*nz,numpy.float32)
    hz = gpuarray.zeros(nx*ny*nz,numpy.float32)

    md = Medium(
        nax = gpuarray.ones(nx*ny*nz,numpy.float32),
        nay = gpuarray.ones(nx*ny*nz,numpy.float32),
        naz = gpuarray.ones(nx*ny*nz,numpy.float32),
    )

    # specify the dipole
    N = nx//2*ny*nz+ny//2*nz+nz//2
    for i in range(N-10, N+10): md.naz[i] = 0.0
    md.naz[nx//2*ny*nz+ny//2*nz+nz//2] = 1.0

    blkDimx = 32
    blkDimy =  4
    blkDimz =  2
    grdDimx = int((nz+blkDimx-1)/blkDimx)
    grdDimy = int((ny+blkDimy-1)/blkDimy)
    grdDimz = int((nx+blkDimz-1)/blkDimz)

    blkDim = (blkDimx,blkDimy,blkDimz)
    grdDim = (grdDimx,grdDimy,grdDimz)

    module = SourceModule(kernel,options=['-O3','-lineinfo','--use_fast_math'])
    dxfield = module.get_function("dxfield")
    dyfield = module.get_function("dyfield")
    dzfield = module.get_function("dzfield")
    exfield = module.get_function("exfield")
    eyfield = module.get_function("eyfield")
    ezfield = module.get_function("ezfield")
    hxfield = module.get_function("hxfield")
    hyfield = module.get_function("hyfield")
    hzfield = module.get_function("hzfield")

    stime = driver.Event()
    ntime = driver.Event()

    stime.record()

    for ts in map(numpy.int32,range(1,ns+1)):
        dxfield(nx, ny, nz, hy, hz, dx, block=blkDim, grid=grdDim)
        dyfield(nx, ny, nz, hx, hz, dy, block=blkDim, grid=grdDim)
        dzfield(ts, nx, ny, nz, hx, hy, dz, block=blkDim, grid=grdDim)
        exfield(nx, ny, nz,*md, dx, ex, block=blkDim, grid=grdDim)
        eyfield(nx, ny, nz,*md, dy, ey, block=blkDim, grid=grdDim)
        ezfield(nx, ny, nz,*md, dz, ez, block=blkDim, grid=grdDim)
        hxfield(nx, ny, nz, ey, ez, hx, block=blkDim, grid=grdDim)
        hyfield(nx, ny, nz, ex, ez, hy, block=blkDim, grid=grdDim)
        hzfield(nx, ny, nz, ex, ey, hz, block=blkDim, grid=grdDim)

    driver.Context.synchronize()

    ntime.record()
    ntime.synchronize()

    time = stime.time_till(ntime)*1e-3
    print(f"Total compute time on GPU: {time:.3f} s")

    print(ez[N-nz//2:N-nz//2+50])


if __name__ == "__main__":
    main()
