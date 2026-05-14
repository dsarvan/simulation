/* File: fdtd41.cu
 * Name: D.Saravanan
 * Date: 28/01/2022
 * Simulation of a gaussian pulse from a dipole antenna in free space
*/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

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


int main() {

    int nx = 100;  /* number of grid points */
    int ny = 100;  /* number of grid points */
    int nz = 100;  /* number of grid points */

    int ns = 120;  /* number of time steps */

    float *dx, *dy, *dz;
    float *ex, *ey, *ez;
    float *hx, *hy, *hz;

    cudaMallocManaged(&dx,nx*ny*nz*sizeof(*dx));
    cudaMallocManaged(&dy,nx*ny*nz*sizeof(*dy));
    cudaMallocManaged(&dz,nx*ny*nz*sizeof(*dz));
    cudaMallocManaged(&ex,nx*ny*nz*sizeof(*ex));
    cudaMallocManaged(&ey,nx*ny*nz*sizeof(*ey));
    cudaMallocManaged(&ez,nx*ny*nz*sizeof(*ez));
    cudaMallocManaged(&hx,nx*ny*nz*sizeof(*hx));
    cudaMallocManaged(&hy,nx*ny*nz*sizeof(*hy));
    cudaMallocManaged(&hz,nx*ny*nz*sizeof(*hz));

    for (int i = 0; i < nx*ny*nz; i++) {
        dx[i] = 0.0f;
        dy[i] = 0.0f;
        dz[i] = 0.0f;
        ex[i] = 0.0f;
        ey[i] = 0.0f;
        ez[i] = 0.0f;
        hx[i] = 0.0f;
        hy[i] = 0.0f;
        hz[i] = 0.0f;
    }

    Medium md;
    cudaMallocManaged(&md.nax,nx*ny*nz*sizeof(*md.nax));
    cudaMallocManaged(&md.nay,nx*ny*nz*sizeof(*md.nay));
    cudaMallocManaged(&md.naz,nx*ny*nz*sizeof(*md.naz));

    for (int i = 0; i < nx*ny*nz; i++) {
        md.nax[i] = 1.0f;
        md.nay[i] = 1.0f;
        md.naz[i] = 1.0f;
    }

    /* specify the dipole */
    int N = nx/2*ny*nz+ny/2*nz+nz/2;
    for (int i = N-10; i < N+10; md.naz[i] = 0.0f, i++);
    md.naz[nx/2*ny*nz+ny/2*nz+nz/2] = 1.0f;

    dim3 grdDim, blkDim;
    blkDim.x = 32; blkDim.y = 4; blkDim.z = 2;
    grdDim.x = (nz+blkDim.x-1)/blkDim.x;
    grdDim.y = (ny+blkDim.y-1)/blkDim.y;
    grdDim.z = (nx+blkDim.z-1)/blkDim.z;

    for (int ts = 1; ts <= ns; ts++) {
        dxfield<<<grdDim, blkDim>>>(nx, ny, nz, hy, hz, dx);
        dyfield<<<grdDim, blkDim>>>(nx, ny, nz, hx, hz, dy);
        dzfield<<<grdDim, blkDim>>>(ts, nx, ny, nz, hx, hy, dz);
        exfield<<<grdDim, blkDim>>>(nx, ny, nz, md, dx, ex);
        eyfield<<<grdDim, blkDim>>>(nx, ny, nz, md, dy, ey);
        ezfield<<<grdDim, blkDim>>>(nx, ny, nz, md, dz, ez);
        hxfield<<<grdDim, blkDim>>>(nx, ny, nz, ey, ez, hx);
        hyfield<<<grdDim, blkDim>>>(nx, ny, nz, ex, ez, hy);
        hzfield<<<grdDim, blkDim>>>(nx, ny, nz, ex, ey, hz);
    }

    cudaDeviceSynchronize();

    cudaFree(md.nax);
    cudaFree(md.nay);
    cudaFree(md.naz);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dz);
    cudaFree(ex);
    cudaFree(ey);
    cudaFree(ez);
    cudaFree(hx);
    cudaFree(hy);
    cudaFree(hz);

    return 0;
}
