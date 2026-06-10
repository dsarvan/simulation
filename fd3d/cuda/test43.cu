/* File: test43.cu
 * Name: D.Saravanan
 * Date: 30/01/2022
 * Simulation of a plane wave pulse striking a dielectric medium and implements
 * the discrete Fourier transform analysis
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <cuda_runtime.h>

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


Medium dielectric(int nx, int ny, int nz, int npml, int rgrid, float dt, float epsr, float sigma) {
    Medium md;
    md.nax = (float*)malloc(nx*ny*nz*sizeof(*md.nax));
    md.nay = (float*)malloc(nx*ny*nz*sizeof(*md.nay));
    md.naz = (float*)malloc(nx*ny*nz*sizeof(*md.naz));
    md.nbx = (float*)malloc(nx*ny*nz*sizeof(*md.nbx));
    md.nby = (float*)malloc(nx*ny*nz*sizeof(*md.nby));
    md.nbz = (float*)malloc(nx*ny*nz*sizeof(*md.nbz));
    for (int i = 0; i < nx*ny*nz; i++) {
        md.nax[i] = 1.0f;
        md.nay[i] = 1.0f;
        md.naz[i] = 1.0f;
        md.nbx[i] = 0.0f;
        md.nby[i] = 0.0f;
        md.nbz[i] = 0.0f;
    }
    float eps0 = 8.854e-12f;  /* vacuum permittivity (F/m) */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for schedule(static)
    for (int i = npml; i < nx-npml; i++) {
        for (int j = npml; j < ny-npml; j++) {
            for (int k = npml; k < nz-npml; k++) {
                float epsn = 1.0f;
                float cond = 0.0f;
                for (int m = -1; m < 2; m++) {
                    for (int n = -1; n < 2; n++) {
                        float x = nx/2.0f-i-1/2.0f;
                        float y = ny/2.0f-j+m/3.0f;
                        float z = nz/2.0f-k+n/3.0f;
                        float d = sqrt(x*x + y*y + z*z);
                        if (d <= rgrid) {
                            epsn += (epsr - 1)/9;
                            cond += sigma/9;
                        }
                    }
                }
                md.nax[i*sx+j*sy+k*sz] = 1/(epsn + cond*dt/eps0);
                md.nbx[i*sx+j*sy+k*sz] = cond*dt/eps0;
            }
        }
    }
    #pragma omp parallel for schedule(static)
    for (int i = npml; i < nx-npml; i++) {
        for (int j = npml; j < ny-npml; j++) {
            for (int k = npml; k < nz-npml; k++) {
                float epsn = 1.0f;
                float cond = 0.0f;
                for (int m = -1; m < 2; m++) {
                    for (int n = -1; n < 2; n++) {
                        float x = nx/2.0f-i+m/3.0f;
                        float y = ny/2.0f-j-1/2.0f;
                        float z = nz/2.0f-k+n/3.0f;
                        float d = sqrt(x*x + y*y + z*z);
                        if (d <= rgrid) {
                            epsn += (epsr - 1)/9;
                            cond += sigma/9;
                        }
                    }
                }
                md.nay[i*sx+j*sy+k*sz] = 1/(epsn + cond*dt/eps0);
                md.nby[i*sx+j*sy+k*sz] = cond*dt/eps0;
            }
        }
    }
    #pragma omp parallel for schedule(static)
    for (int i = npml; i < nx-npml; i++) {
        for (int j = npml; j < ny-npml; j++) {
            for (int k = npml; k < nz-npml; k++) {
                float epsn = 1.0f;
                float cond = 0.0f;
                for (int m = -1; m < 2; m++) {
                    for (int n = -1; n < 2; n++) {
                        float x = nx/2.0f-i+m/3.0f;
                        float y = ny/2.0f-j+n/3.0f;
                        float z = nz/2.0f-k-1/2.0f;
                        float d = sqrt(x*x + y*y + z*z);
                        if (d <= rgrid) {
                            epsn += (epsr - 1)/9;
                            cond += sigma/9;
                        }
                    }
                }
                md.naz[i*sx+j*sy+k*sz] = 1/(epsn + cond*dt/eps0);
                md.nbz[i*sx+j*sy+k*sz] = cond*dt/eps0;
            }
        }
    }
    return md;
}


PMLayer pmlparam(int nx, int ny, int nz, int npml) {
    /* perfectly matched layer parameters */
    PMLayer pml;
    pml.fx1 = (float*)malloc(nx*sizeof(*pml.fx1));
    pml.fx2 = (float*)malloc(nx*sizeof(*pml.fx2));
    pml.fx3 = (float*)malloc(nx*sizeof(*pml.fx3));
    pml.fy1 = (float*)malloc(ny*sizeof(*pml.fy1));
    pml.fy2 = (float*)malloc(ny*sizeof(*pml.fy2));
    pml.fy3 = (float*)malloc(ny*sizeof(*pml.fy3));
    pml.fz1 = (float*)malloc(nz*sizeof(*pml.fz1));
    pml.fz2 = (float*)malloc(nz*sizeof(*pml.fz2));
    pml.fz3 = (float*)malloc(nz*sizeof(*pml.fz3));
    pml.gx1 = (float*)malloc(nx*sizeof(*pml.gx1));
    pml.gx2 = (float*)malloc(nx*sizeof(*pml.gx2));
    pml.gx3 = (float*)malloc(nx*sizeof(*pml.gx3));
    pml.gy1 = (float*)malloc(ny*sizeof(*pml.gy1));
    pml.gy2 = (float*)malloc(ny*sizeof(*pml.gy2));
    pml.gy3 = (float*)malloc(ny*sizeof(*pml.gy3));
    pml.gz1 = (float*)malloc(nz*sizeof(*pml.gz1));
    pml.gz2 = (float*)malloc(nz*sizeof(*pml.gz2));
    pml.gz3 = (float*)malloc(nz*sizeof(*pml.gz3));
    for (int i = 0; i < nx; i++) {
        pml.fx1[i] = 0.0f;
        pml.fx2[i] = 1.0f;
        pml.fx3[i] = 1.0f;
        pml.gx1[i] = 0.0f;
        pml.gx2[i] = 1.0f;
        pml.gx3[i] = 1.0f;
    }
    for (int i = 0; i < ny; i++) {
        pml.fy1[i] = 0.0f;
        pml.fy2[i] = 1.0f;
        pml.fy3[i] = 1.0f;
        pml.gy1[i] = 0.0f;
        pml.gy2[i] = 1.0f;
        pml.gy3[i] = 1.0f;
    }
    for (int i = 0; i < nz; i++) {
        pml.fz1[i] = 0.0f;
        pml.fz2[i] = 1.0f;
        pml.fz3[i] = 1.0f;
        pml.gz1[i] = 0.0f;
        pml.gz2[i] = 1.0f;
        pml.gz3[i] = 1.0f;
    }
    for (int n = 0; n < npml; n++) {
        float xm = 0.33f*(npml-n)/npml*(npml-n)/npml*(npml-n)/npml;
        float xn = 0.33f*(npml-n-0.5f)/npml*(npml-n-0.5f)/npml*(npml-n-0.5f)/npml;
        pml.fx1[n] = pml.fx1[nx-1-n] = pml.fy1[n] = pml.fy1[ny-1-n] = pml.fz1[n] = pml.fz1[nz-1-n] = xm;
        pml.gx1[n] = pml.gx1[nx-1-n] = pml.gy1[n] = pml.gy1[ny-1-n] = pml.gz1[n] = pml.gz1[nz-1-n] = xn;
        pml.fx2[n] = pml.fx2[nx-1-n] = pml.fy2[n] = pml.fy2[ny-1-n] = pml.fz2[n] = pml.fz2[nz-1-n] = 1/(1+xn);
        pml.gx2[n] = pml.gx2[nx-1-n] = pml.gy2[n] = pml.gy2[ny-1-n] = pml.gz2[n] = pml.gz2[nz-1-n] = 1/(1+xm);
        pml.fx3[n] = pml.fx3[nx-1-n] = pml.fy3[n] = pml.fy3[ny-1-n] = pml.fz3[n] = pml.fz3[nz-1-n] = (1-xn)/(1+xn);
        pml.gx3[n] = pml.gx3[nx-1-n] = pml.gy3[n] = pml.gy3[ny-1-n] = pml.gz3[n] = pml.gz3[nz-1-n] = (1-xm)/(1+xm);
    }
    return pml;
}


int main() {

    int nx = 156;  /* number of grid points */
    int ny = 156;  /* number of grid points */
    int nz = 156;  /* number of grid points */

    int ns = 500;  /* number of time steps */

    float *ezi, *hxi;
    cudaMalloc(&ezi,ny*sizeof(*ezi));
    cudaMalloc(&hxi,ny*sizeof(*hxi));

    cudaMemset(ezi,0,ny*sizeof(*ezi));
    cudaMemset(hxi,0,ny*sizeof(*hxi));

    float *dx, *dy, *dz;
    float *ex, *ey, *ez;
    float *ix, *iy, *iz;
    float *hx, *hy, *hz;
    cudaMalloc(&dx,nx*ny*nz*sizeof(*dx));
    cudaMalloc(&dy,nx*ny*nz*sizeof(*dy));
    cudaMalloc(&dz,nx*ny*nz*sizeof(*dz));
    cudaMalloc(&ex,nx*ny*nz*sizeof(*ex));
    cudaMalloc(&ey,nx*ny*nz*sizeof(*ey));
    cudaMalloc(&ez,nx*ny*nz*sizeof(*ez));
    cudaMalloc(&ix,nx*ny*nz*sizeof(*ix));
    cudaMalloc(&iy,nx*ny*nz*sizeof(*iy));
    cudaMalloc(&iz,nx*ny*nz*sizeof(*iz));
    cudaMalloc(&hx,nx*ny*nz*sizeof(*hx));
    cudaMalloc(&hy,nx*ny*nz*sizeof(*hy));
    cudaMalloc(&hz,nx*ny*nz*sizeof(*hz));

    cudaMemset(dx,0,nx*ny*nz*sizeof(*dx));
    cudaMemset(dy,0,nx*ny*nz*sizeof(*dy));
    cudaMemset(dz,0,nx*ny*nz*sizeof(*dz));
    cudaMemset(ex,0,nx*ny*nz*sizeof(*ex));
    cudaMemset(ey,0,nx*ny*nz*sizeof(*ey));
    cudaMemset(ez,0,nx*ny*nz*sizeof(*ez));
    cudaMemset(ix,0,nx*ny*nz*sizeof(*ix));
    cudaMemset(iy,0,nx*ny*nz*sizeof(*iy));
    cudaMemset(iz,0,nx*ny*nz*sizeof(*iz));
    cudaMemset(hx,0,nx*ny*nz*sizeof(*hx));
    cudaMemset(hy,0,nx*ny*nz*sizeof(*hy));
    cudaMemset(hz,0,nx*ny*nz*sizeof(*hz));

    float *idx, *idy, *idz;
    float *ihx, *ihy, *ihz;
    cudaMalloc(&idx,nx*ny*nz*sizeof(*idx));
    cudaMalloc(&idy,nx*ny*nz*sizeof(*idy));
    cudaMalloc(&idz,nx*ny*nz*sizeof(*idz));
    cudaMalloc(&ihx,nx*ny*nz*sizeof(*ihx));
    cudaMalloc(&ihy,nx*ny*nz*sizeof(*ihy));
    cudaMalloc(&ihz,nx*ny*nz*sizeof(*ihz));

    cudaMemset(idx,0,nx*ny*nz*sizeof(*idx));
    cudaMemset(idy,0,nx*ny*nz*sizeof(*idy));
    cudaMemset(idz,0,nx*ny*nz*sizeof(*idz));
    cudaMemset(ihx,0,nx*ny*nz*sizeof(*ihx));
    cudaMemset(ihy,0,nx*ny*nz*sizeof(*ihy));
    cudaMemset(ihz,0,nx*ny*nz*sizeof(*ihz));

    float *bc;
    cudaMalloc(&bc,4*sizeof(*bc));
    cudaMemset(bc,0,4*sizeof(*bc));

    int npml = 8;  /* pml thickness */
    PMLayer hpml = pmlparam(nx, ny, nz, npml);

    PMLayer pml;
    cudaMalloc(&pml.fx1,nx*sizeof(*pml.fx1));
    cudaMalloc(&pml.fx2,nx*sizeof(*pml.fx2));
    cudaMalloc(&pml.fx3,nx*sizeof(*pml.fx3));
    cudaMalloc(&pml.fy1,ny*sizeof(*pml.fy1));
    cudaMalloc(&pml.fy2,ny*sizeof(*pml.fy2));
    cudaMalloc(&pml.fy3,ny*sizeof(*pml.fy3));
    cudaMalloc(&pml.fz1,nz*sizeof(*pml.fz1));
    cudaMalloc(&pml.fz2,nz*sizeof(*pml.fz2));
    cudaMalloc(&pml.fz3,nz*sizeof(*pml.fz3));
    cudaMalloc(&pml.gx1,nx*sizeof(*pml.gx1));
    cudaMalloc(&pml.gx2,nx*sizeof(*pml.gx2));
    cudaMalloc(&pml.gx3,nx*sizeof(*pml.gx3));
    cudaMalloc(&pml.gy1,ny*sizeof(*pml.gy1));
    cudaMalloc(&pml.gy2,ny*sizeof(*pml.gy2));
    cudaMalloc(&pml.gy3,ny*sizeof(*pml.gy3));
    cudaMalloc(&pml.gz1,nz*sizeof(*pml.gz1));
    cudaMalloc(&pml.gz2,nz*sizeof(*pml.gz2));
    cudaMalloc(&pml.gz3,nz*sizeof(*pml.gz3));

    cudaMemcpy(pml.fx1,hpml.fx1,nx*sizeof(*pml.fx1),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.fx2,hpml.fx2,nx*sizeof(*pml.fx2),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.fx3,hpml.fx3,nx*sizeof(*pml.fx3),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.fy1,hpml.fy1,ny*sizeof(*pml.fy1),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.fy2,hpml.fy2,ny*sizeof(*pml.fy2),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.fy3,hpml.fy3,ny*sizeof(*pml.fy3),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.fz1,hpml.fz1,nz*sizeof(*pml.fz1),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.fz2,hpml.fz2,nz*sizeof(*pml.fz2),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.fz3,hpml.fz3,nz*sizeof(*pml.fz3),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.gx1,hpml.gx1,nx*sizeof(*pml.gx1),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.gx2,hpml.gx2,nx*sizeof(*pml.gx2),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.gx3,hpml.gx3,nx*sizeof(*pml.gx3),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.gy1,hpml.gy1,ny*sizeof(*pml.gy1),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.gy2,hpml.gy2,ny*sizeof(*pml.gy2),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.gy3,hpml.gy3,ny*sizeof(*pml.gy3),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.gz1,hpml.gz1,nz*sizeof(*pml.gz1),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.gz2,hpml.gz2,nz*sizeof(*pml.gz2),cudaMemcpyHostToDevice);
    cudaMemcpy(pml.gz3,hpml.gz3,nz*sizeof(*pml.gz3),cudaMemcpyHostToDevice);

    free(hpml.fx1);
    free(hpml.fx2);
    free(hpml.fx3);
    free(hpml.fy1);
    free(hpml.fy2);
    free(hpml.fy3);
    free(hpml.fz1);
    free(hpml.fz2);
    free(hpml.fz3);
    free(hpml.gx1);
    free(hpml.gx2);
    free(hpml.gx3);
    free(hpml.gy1);
    free(hpml.gy2);
    free(hpml.gy3);
    free(hpml.gz1);
    free(hpml.gz2);
    free(hpml.gz3);

    float ds = 0.01f;  /* spatial step (m) */
    float dt = ds/6e8f;  /* time step (s) */
    float epsr = 30.0f;  /* relative permittivity */
    float sigma = 0.30f;  /* conductivity (S/m) */
    float radius = 0.10f;  /* sphere radius (m) */
    int rgrid = (int)rintf(radius/ds);  /* radius in FDTD grid cell units */
    Medium hmd = dielectric(nx, ny, nz, npml, rgrid, dt, epsr, sigma);

    Medium md;
    cudaMalloc(&md.nax,nx*ny*nz*sizeof(*md.nax));
    cudaMalloc(&md.nay,nx*ny*nz*sizeof(*md.nay));
    cudaMalloc(&md.naz,nx*ny*nz*sizeof(*md.naz));
    cudaMalloc(&md.nbx,nx*ny*nz*sizeof(*md.nbx));
    cudaMalloc(&md.nby,nx*ny*nz*sizeof(*md.nby));
    cudaMalloc(&md.nbz,nx*ny*nz*sizeof(*md.nbz));

    cudaMemcpy(md.nax,hmd.nax,nx*ny*nz*sizeof(*md.nax),cudaMemcpyHostToDevice);
    cudaMemcpy(md.nay,hmd.nay,nx*ny*nz*sizeof(*md.nay),cudaMemcpyHostToDevice);
    cudaMemcpy(md.naz,hmd.naz,nx*ny*nz*sizeof(*md.naz),cudaMemcpyHostToDevice);
    cudaMemcpy(md.nbx,hmd.nbx,nx*ny*nz*sizeof(*md.nbx),cudaMemcpyHostToDevice);
    cudaMemcpy(md.nby,hmd.nby,nx*ny*nz*sizeof(*md.nby),cudaMemcpyHostToDevice);
    cudaMemcpy(md.nbz,hmd.nbz,nx*ny*nz*sizeof(*md.nbz),cudaMemcpyHostToDevice);

    free(hmd.nax);
    free(hmd.nay);
    free(hmd.naz);
    free(hmd.nbx);
    free(hmd.nby);
    free(hmd.nbz);

    /* frequency 50 MHz, 200 MHz, 500 MHz */
    float *freq;
    float nfreq[] = {50e6f, 200e6f, 500e6f};
    int nf = (sizeof nfreq)/(sizeof nfreq[0]);  /* number of frequencies */
    cudaMalloc(&freq,nf*sizeof(*freq));
    cudaMemcpy(freq,nfreq,nf*sizeof(*freq),cudaMemcpyHostToDevice);

    FTrans ft;
    cudaMalloc(&ft.rpt,nf*nx*ny*sizeof(*ft.rpt));
    cudaMalloc(&ft.ipt,nf*nx*ny*sizeof(*ft.ipt));
    cudaMalloc(&ft.rin,nf*sizeof(*ft.rin));
    cudaMalloc(&ft.iin,nf*sizeof(*ft.iin));

    cudaMemset(ft.rpt,0,nf*nx*ny*sizeof(*ft.rpt));
    cudaMemset(ft.ipt,0,nf*nx*ny*sizeof(*ft.ipt));
    cudaMemset(ft.rin,0,nf*sizeof(*ft.rin));
    cudaMemset(ft.iin,0,nf*sizeof(*ft.iin));

    float *amplt = (float*)malloc(nf*ny*sizeof(*amplt));
    float *phase = (float*)malloc(nf*ny*sizeof(*phase));

    memset(amplt,0,nf*ny*sizeof(*amplt));
    memset(phase,0,nf*ny*sizeof(*phase));

    dim3 blk0Dim(1,1,1);
    dim3 grd0Dim(1,1,1);

    dim3 grd1Dim, blk1Dim;
    blk1Dim.x = 256;
    grd1Dim.x = (ny+blk1Dim.x-1)/blk1Dim.x;

    dim3 grd2Dim, blk2Dim;
    blk2Dim.x = 16;
    blk2Dim.y = 16;
    grd2Dim.x = (ny+blk2Dim.x-1)/blk2Dim.x;
    grd2Dim.y = (nx+blk2Dim.y-1)/blk2Dim.y;

    dim3 grd3Dim, blk3Dim;
    blk3Dim.x = 32;
    blk3Dim.y = 4;
    blk3Dim.z = 2;
    grd3Dim.x = (nz+blk3Dim.x-1)/blk3Dim.x;
    grd3Dim.y = (ny+blk3Dim.y-1)/blk3Dim.y;
    grd3Dim.z = (nx+blk3Dim.z-1)/blk3Dim.z;

    cudaEvent_t stime, ntime;
    cudaEventCreate(&stime);
    cudaEventCreate(&ntime);

    cudaEventRecord(stime, 0);

    for (int ts = 1; ts <= ns; ts++) {
        ezincnt<<<grd1Dim, blk1Dim>>>(ny, hxi, ezi);
        ezsrcnt<<<grd0Dim, blk0Dim>>>(ts, ny, npml, bc, ezi);
        dxfield<<<grd3Dim, blk3Dim>>>(nx, ny, nz, pml, hy, hz, idx, dx);
        dyfield<<<grd3Dim, blk3Dim>>>(nx, ny, nz, pml, hx, hz, idy, dy);
        dzfield<<<grd3Dim, blk3Dim>>>(nx, ny, nz, pml, hx, hy, idz, dz);
        incntdy<<<grd2Dim, blk2Dim>>>(nx, ny, nz, npml, hxi, dy);
        incntdz<<<grd2Dim, blk2Dim>>>(nx, ny, nz, npml, hxi, dz);
        exfield<<<grd3Dim, blk3Dim>>>(nx, ny, nz, md, ix, dx, ex);
        eyfield<<<grd3Dim, blk3Dim>>>(nx, ny, nz, md, iy, dy, ey);
        ezfield<<<grd3Dim, blk3Dim>>>(nx, ny, nz, md, iz, dz, ez);
        fourinc<<<grd0Dim, blk0Dim>>>(ts, nf, npml, dt, freq, ezi, ft);
        fourier<<<grd2Dim, blk2Dim>>>(ts, nf, nx, ny, nz, dt, freq, ez, ft);
        hxincnt<<<grd1Dim, blk1Dim>>>(ny, ezi, hxi);
        hxfield<<<grd3Dim, blk3Dim>>>(nx, ny, nz, pml, ey, ez, ihx, hx);
        hyfield<<<grd3Dim, blk3Dim>>>(nx, ny, nz, pml, ex, ez, ihy, hy);
        hzfield<<<grd3Dim, blk3Dim>>>(nx, ny, nz, pml, ex, ey, ihz, hz);
        incnthx<<<grd2Dim, blk2Dim>>>(nx, ny, nz, npml, ezi, hx);
        incnthy<<<grd2Dim, blk2Dim>>>(nx, ny, nz, npml, ezi, hy);
    }

    cudaDeviceSynchronize();

    cudaFree(pml.fx1);
    cudaFree(pml.fx2);
    cudaFree(pml.fx3);
    cudaFree(pml.fy1);
    cudaFree(pml.fy2);
    cudaFree(pml.fy3);
    cudaFree(pml.fz1);
    cudaFree(pml.fz2);
    cudaFree(pml.fz3);
    cudaFree(pml.gx1);
    cudaFree(pml.gx2);
    cudaFree(pml.gx3);
    cudaFree(pml.gy1);
    cudaFree(pml.gy2);
    cudaFree(pml.gy3);
    cudaFree(pml.gz1);
    cudaFree(pml.gz2);
    cudaFree(pml.gz3);
    cudaFree(md.nax);
    cudaFree(md.nay);
    cudaFree(md.naz);
    cudaFree(md.nbx);
    cudaFree(md.nby);
    cudaFree(md.nbz);
    cudaFree(freq);

    FTrans nft;
    nft.rpt = (float*)malloc(nf*nx*ny*sizeof(*nft.rpt));
    nft.ipt = (float*)malloc(nf*nx*ny*sizeof(*nft.ipt));
    nft.rin = (float*)malloc(nf*sizeof(*nft.rin));
    nft.iin = (float*)malloc(nf*sizeof(*nft.iin));

    cudaMemcpy(nft.rpt,ft.rpt,nf*nx*ny*sizeof(*nft.rpt),cudaMemcpyDeviceToHost);
    cudaMemcpy(nft.ipt,ft.ipt,nf*nx*ny*sizeof(*nft.ipt),cudaMemcpyDeviceToHost);
    cudaMemcpy(nft.rin,ft.rin,nf*sizeof(*nft.rin),cudaMemcpyDeviceToHost);
    cudaMemcpy(nft.iin,ft.iin,nf*sizeof(*nft.iin),cudaMemcpyDeviceToHost);

    cudaFree(ft.rpt);
    cudaFree(ft.ipt);
    cudaFree(ft.rin);
    cudaFree(ft.iin);

    /* calculate the amplitude and phase at each frequency */
    for (int n = 0; n < nf; n++) {
        for (int j = npml-1; j < ny-npml+1; j++) {
            int m = n*ny+j, k = n*nx*ny+nx/2*ny+j;
            amplt[m] = 1/hypotf(nft.rin[n],nft.iin[n]) * hypotf(nft.rpt[k],nft.ipt[k]);
            phase[m] = atan2f(nft.ipt[k],nft.rpt[k]) - atan2f(nft.iin[n],nft.rin[n]);
        }
    }

    free(nft.rpt);
    free(nft.ipt);
    free(nft.rin);
    free(nft.iin);

    cudaEventRecord(ntime, 0);
    cudaEventSynchronize(ntime);

    float time;
    cudaEventElapsedTime(&time, stime, ntime);
    printf("Total compute time on GPU: %.3f s\n", time/1000.0f);

    cudaEventDestroy(stime);
    cudaEventDestroy(ntime);

    float *nez = (float*)malloc(nx*ny*nz*sizeof(*nez));
    cudaMemcpy(nez,ez,nx*ny*nz*sizeof(*nez),cudaMemcpyDeviceToHost);

    int N = nx/2*ny*nz+ny/2*nz+nz/2;
    for (int i = N-nz/2; i < N-nz/2+50; i++)
        printf("%e\n", nez[i]);
    for (int i = 2*ny; i < 2*ny+(ny-50); i++)
        printf("%e\n", amplt[i]);

    free(amplt);
    free(phase);
    free(nez);

    cudaFree(ezi);
    cudaFree(hxi);
    cudaFree(idx);
    cudaFree(idy);
    cudaFree(idz);
    cudaFree(ihx);
    cudaFree(ihy);
    cudaFree(ihz);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dz);
    cudaFree(ex);
    cudaFree(ey);
    cudaFree(ez);
    cudaFree(ix);
    cudaFree(iy);
    cudaFree(iz);
    cudaFree(hx);
    cudaFree(hy);
    cudaFree(hz);

    return 0;
}
