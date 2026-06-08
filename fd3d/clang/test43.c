/* File: test43.c
 * Name: D.Saravanan
 * Date: 30/01/2022
 * Simulation of a plane wave pulse striking a dielectric medium and implements
 * the discrete Fourier transform analysis
*/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>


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


float gaussian(int ts, int t0, float sigma) {
    return expf(-0.5f*(ts - t0)/sigma*(ts - t0)/sigma);
}


void fourinc(int ts, int nf, int npml, float dt, float *freq, float *ezi, FTrans ft) {
    /* calculate the Fourier transform of input source */
    for (int n = 0; n < nf; n++) {
        ft.rin[n] += cosf(2*M_PI*freq[n]*dt*ts) * ezi[npml-1];
        ft.iin[n] -= sinf(2*M_PI*freq[n]*dt*ts) * ezi[npml-1];
    }
}


void fourier(int ts, int nf, int nx, int ny, int nz, float dt, float *freq, float *ez, FTrans ft) {
    /* calculate the Fourier transform of Ez field */
    const int sx = nx*ny, sy = ny*nz;
    for (int n = 0; n < nf; n++) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                ft.rpt[n*sx+i*ny+j] += cosf(2*M_PI*freq[n]*dt*ts) * ez[i*sy+j*nz+nz/2];
                ft.ipt[n*sx+i*ny+j] -= sinf(2*M_PI*freq[n]*dt*ts) * ez[i*sy+j*nz+nz/2];
            }
        }
    }
}


void ezincnt(int ny, float *hxi, float *ezi) {
    /* calculate the incident Ez */
    #pragma omp parallel for
    for (int j = 1; j < ny; j++) {
        ezi[j] += 0.5f * (hxi[j-1] - hxi[j]);
    }
}


void ezsrcnt(int ts, int ny, int npml, float *bc, float *ezi) {
    /* absorbing boundary conditions */
    ezi[0] = bc[0], bc[0] = bc[1], bc[1] = ezi[1];
    ezi[ny-1] = bc[3], bc[3] = bc[2], bc[2] = ezi[ny-2];
    /* put a Gaussian pulse at the low end */
    ezi[npml/2] = gaussian(ts, 20, 8.0f);
}


void dxfield(int nx, int ny, int nz, PMLayer pml, float *hy, float *hz, float *idx, float *dx) {
    /* calculate the electric flux density Dx */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < nx; i++) {
        for (int j = 1; j < ny; j++) {
            for (int k = 1; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                idx[n] += hz[n] - hz[n-sy] - hy[n] + hy[n-sz];
                dx[n] = pml.gy3[j] * pml.gz3[k] * dx[n] + pml.gy2[j] * pml.gz2[k] * (0.5f * (hz[n] - hz[n-sy] - hy[n] + hy[n-sz]) + pml.gx1[i] * idx[n]);
            }
        }
    }
}


void dyfield(int nx, int ny, int nz, PMLayer pml, float *hx, float *hz, float *idy, float *dy) {
    /* calculate the electric flux density Dy */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < nx; i++) {
        for (int j = 1; j < ny; j++) {
            for (int k = 1; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                idy[n] += hx[n] - hx[n-sz] - hz[n] + hz[n-sx];
                dy[n] = pml.gx3[i] * pml.gz3[k] * dy[n] + pml.gx2[i] * pml.gz2[k] * (0.5f * (hx[n] - hx[n-sz] - hz[n] + hz[n-sx]) + pml.gy1[j] * idy[n]);
            }
        }
    }
}


void dzfield(int nx, int ny, int nz, PMLayer pml, float *hx, float *hy, float *idz, float *dz) {
    /* calculate the electric flux density Dz */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < nx; i++) {
        for (int j = 1; j < ny; j++) {
            for (int k = 1; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                idz[n] += hy[n] - hy[n-sx] - hx[n] + hx[n-sy];
                dz[n] = pml.gx3[i] * pml.gy3[j] * dz[n] + pml.gx2[i] * pml.gy2[j] * (0.5f * (hy[n] - hy[n-sx] - hx[n] + hx[n-sy]) + pml.gz1[k] * idz[n]);
            }
        }
    }
}


void incntdy(int nx, int ny, int nz, int npml, float *hxi, float *dy) {
    /* incident Dy values */
    const int sx = ny*nz, sy = nz;
    #pragma omp parallel for schedule(static)
    for (int i = npml-1; i < nx-npml+1; i++) {
        for (int j = npml-1; j < ny-npml+1; j++) {
            dy[i*sx+j*sy+(npml-1)] -= 0.5f * hxi[j];
            dy[i*sx+j*sy+(nz-npml)] += 0.5f * hxi[j];
        }
    }
}


void incntdz(int nx, int ny, int nz, int npml, float *hxi, float *dz) {
    /* incident Dz values */
    const int sx = ny*nz, sy = nz;
    #pragma omp parallel for schedule(static)
    for (int i = npml-1; i < nx-npml+1; i++) {
        for (int k = npml-1; k < nz-npml+1; k++) {
            dz[i*sx+(npml-1)*sy+k] += 0.5f * hxi[npml-2];
            dz[i*sx+(ny-npml)*sy+k] -= 0.5f * hxi[ny-npml];
        }
    }
}


void exfield(int nx, int ny, int nz, Medium md, float *ix, float *dx, float *ex) {
    /* calculate the Ex field from Dx */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                ex[n] = md.nax[n] * (dx[n] - ix[n]);
                ix[n] += md.nbx[n] * ex[n];
            }
        }
    }
}


void eyfield(int nx, int ny, int nz, Medium md, float *iy, float *dy, float *ey) {
    /* calculate the Ey field from Dy */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                ey[n] = md.nay[n] * (dy[n] - iy[n]);
                iy[n] += md.nby[n] * ey[n];
            }
        }
    }
}


void ezfield(int nx, int ny, int nz, Medium md, float *iz, float *dz, float *ez) {
    /* calculate the Ez field from Dz */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                ez[n] = md.naz[n] * (dz[n] - iz[n]);
                iz[n] += md.nbz[n] * ez[n];
            }
        }
    }
}


void hxincnt(int ny, float *ezi, float *hxi) {
    /* calculate the incident Hx */
    #pragma omp parallel for
    for (int j = 0; j < ny-1; j++) {
        hxi[j] += 0.5f * (ezi[j] - ezi[j+1]);
    }
}


void hxfield(int nx, int ny, int nz, PMLayer pml, float *ey, float *ez, float *ihx, float *hx) {
    /* calculate the Hx field */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny-1; j++) {
            for (int k = 0; k < nz-1; k++) {
                int n = i*sx+j*sy+k*sz;
                ihx[n] += ey[n+sz] - ey[n] - ez[n+sy] + ez[n];
                hx[n] = pml.fy3[j] * pml.fz3[k] * hx[n] + pml.fy2[j] * pml.fz2[k] * (0.5f * (ey[n+sz] - ey[n] - ez[n+sy] + ez[n]) + pml.fx1[i] * ihx[n]);
            }
        }
    }
}


void hyfield(int nx, int ny, int nz, PMLayer pml, float *ex, float *ez, float *ihy, float *hy) {
    /* calculate the Hy field */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nx-1; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz-1; k++) {
                int n = i*sx+j*sy+k*sz;
                ihy[n] += ez[n+sx] - ez[n] - ex[n+sz] + ex[n];
                hy[n] = pml.fx3[i] * pml.fz3[k] * hy[n] + pml.fx2[i] * pml.fz2[k] * (0.5f * (ez[n+sx] - ez[n] - ex[n+sz] + ex[n]) + pml.fy1[j] * ihy[n]);
            }
        }
    }
}


void hzfield(int nx, int ny, int nz, PMLayer pml, float *ex, float *ey, float *ihz, float *hz) {
    /* calculate the Hz field */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nx-1; i++) {
        for (int j = 0; j < ny-1; j++) {
            for (int k = 0; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                ihz[n] += ex[n+sy] - ex[n] - ey[n+sx] + ey[n];
                hz[n] = pml.fx3[i] * pml.fy3[j] * hz[n] + pml.fx2[i] * pml.fy2[j] * (0.5f * (ex[n+sy] - ex[n] - ey[n+sx] + ey[n]) + pml.fz1[k] * ihz[n]);
            }
        }
    }
}


void incnthx(int nx, int ny, int nz, int npml, float *ezi, float *hx) {
    /* incident Hx values */
    const int sx = ny*nz, sy = nz;
    #pragma omp parallel for schedule(static)
    for (int i = npml-1; i < nx-npml+1; i++) {
        for (int k = npml-1; k < nz-npml+1; k++) {
            hx[i*sx+(npml-2)*sy+k] += 0.5f * ezi[npml-1];
            hx[i*sx+(ny-npml)*sy+k] -= 0.5f * ezi[ny-npml];
        }
    }
}


void incnthy(int nx, int ny, int nz, int npml, float *ezi, float *hy) {
    /* incident Hy values */
    const int sx = ny*nz, sy = nz;
    #pragma omp parallel for schedule(static)
    for (int j = npml-1; j < ny-npml+1; j++) {
        for (int k = npml-1; k < nz-npml+1; k++) {
            hy[(npml-2)*sx+j*sy+k] -= 0.5f * ezi[j];
            hy[(nx-npml)*sx+j*sy+k] += 0.5f * ezi[j];
        }
    }
}


Medium dielectric(int nx, int ny, int nz, int npml, int rgrid, float dt, float epsr, float sigma) {
    Medium md;
    md.nax = malloc(nx*ny*nz*sizeof(*md.nax));
    md.nay = malloc(nx*ny*nz*sizeof(*md.nay));
    md.naz = malloc(nx*ny*nz*sizeof(*md.naz));
    md.nbx = malloc(nx*ny*nz*sizeof(*md.nbx));
    md.nby = malloc(nx*ny*nz*sizeof(*md.nby));
    md.nbz = malloc(nx*ny*nz*sizeof(*md.nbz));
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
    pml.fx1 = malloc(nx*sizeof(*pml.fx1));
    pml.fx2 = malloc(nx*sizeof(*pml.fx2));
    pml.fx3 = malloc(nx*sizeof(*pml.fx3));
    pml.fy1 = malloc(ny*sizeof(*pml.fy1));
    pml.fy2 = malloc(ny*sizeof(*pml.fy2));
    pml.fy3 = malloc(ny*sizeof(*pml.fy3));
    pml.fz1 = malloc(nz*sizeof(*pml.fz1));
    pml.fz2 = malloc(nz*sizeof(*pml.fz2));
    pml.fz3 = malloc(nz*sizeof(*pml.fz3));
    pml.gx1 = malloc(nx*sizeof(*pml.gx1));
    pml.gx2 = malloc(nx*sizeof(*pml.gx2));
    pml.gx3 = malloc(nx*sizeof(*pml.gx3));
    pml.gy1 = malloc(ny*sizeof(*pml.gy1));
    pml.gy2 = malloc(ny*sizeof(*pml.gy2));
    pml.gy3 = malloc(ny*sizeof(*pml.gy3));
    pml.gz1 = malloc(nz*sizeof(*pml.gz1));
    pml.gz2 = malloc(nz*sizeof(*pml.gz2));
    pml.gz3 = malloc(nz*sizeof(*pml.gz3));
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

    float *ezi = malloc(ny*sizeof(*ezi));
    float *hxi = malloc(ny*sizeof(*hxi));

    for (int i = 0; i < ny; i++) {
        ezi[i] = 0.0f;
        hxi[i] = 0.0f;
    }

    float *dx = malloc(nx*ny*nz*sizeof(*dx));
    float *dy = malloc(nx*ny*nz*sizeof(*dy));
    float *dz = malloc(nx*ny*nz*sizeof(*dz));
    float *ex = malloc(nx*ny*nz*sizeof(*ex));
    float *ey = malloc(nx*ny*nz*sizeof(*ey));
    float *ez = malloc(nx*ny*nz*sizeof(*ez));
    float *ix = malloc(nx*ny*nz*sizeof(*ix));
    float *iy = malloc(nx*ny*nz*sizeof(*iy));
    float *iz = malloc(nx*ny*nz*sizeof(*iz));
    float *hx = malloc(nx*ny*nz*sizeof(*hx));
    float *hy = malloc(nx*ny*nz*sizeof(*hy));
    float *hz = malloc(nx*ny*nz*sizeof(*hz));

    for (int i = 0; i < nx*ny*nz; i++) {
        dx[i] = 0.0f;
        dy[i] = 0.0f;
        dz[i] = 0.0f;
        ex[i] = 0.0f;
        ey[i] = 0.0f;
        ez[i] = 0.0f;
        ix[i] = 0.0f;
        iy[i] = 0.0f;
        iz[i] = 0.0f;
        hx[i] = 0.0f;
        hy[i] = 0.0f;
        hz[i] = 0.0f;
    }

    float *idx = malloc(nx*ny*nz*sizeof(*idx));
    float *idy = malloc(nx*ny*nz*sizeof(*idy));
    float *idz = malloc(nx*ny*nz*sizeof(*idz));
    float *ihx = malloc(nx*ny*nz*sizeof(*ihx));
    float *ihy = malloc(nx*ny*nz*sizeof(*ihy));
    float *ihz = malloc(nx*ny*nz*sizeof(*ihz));

    for (int i = 0; i < nx*ny*nz; i++) {
        idx[i] = 0.0f;
        idy[i] = 0.0f;
        idz[i] = 0.0f;
        ihx[i] = 0.0f;
        ihy[i] = 0.0f;
        ihz[i] = 0.0f;
    }

    float bc[4] = {0.0f};

    int npml = 8;  /* pml thickness */
    PMLayer pml = pmlparam(nx, ny, nz, npml);

    float ds = 0.01f;  /* spatial step (m) */
    float dt = ds/6e8f;  /* time step (s) */
    float epsr = 30.0f;  /* relative permittivity */
    float sigma = 0.30f;  /* conductivity (S/m) */
    float radius = 0.10f;  /* sphere radius (m) */
    int rgrid = (int)rintf(radius/ds);  /* radius in FDTD grid cell units */
    Medium md = dielectric(nx, ny, nz, npml, rgrid, dt, epsr, sigma);

    /* frequency 50 MHz, 200 MHz, 500 MHz */
    float freq[] = {50e6f, 200e6f, 500e6f};
    int nf = (sizeof freq)/(sizeof freq[0]);  /* number of frequencies */

    FTrans ft;
    ft.rpt = malloc(nf*nx*ny*sizeof(*ft.rpt));
    ft.ipt = malloc(nf*nx*ny*sizeof(*ft.ipt));
    ft.rin = malloc(nf*sizeof(*ft.rin));
    ft.iin = malloc(nf*sizeof(*ft.iin));

    for (int i = 0; i < nf*nx*ny; i++) {
        ft.rpt[i] = 0.0f;
        ft.ipt[i] = 0.0f;
    }

    for (int i = 0; i < nf; i++) {
        ft.rin[i] = 0.0f;
        ft.iin[i] = 0.0f;
    }

    float *amplt = malloc(nf*ny*sizeof(*amplt));
    float *phase = malloc(nf*ny*sizeof(*phase));

    for (int i = 0; i < nf*ny; i++) {
        amplt[i] = 0.0f;
        phase[i] = 0.0f;
    }

    float stime = omp_get_wtime();

    for (int ts = 1; ts <= ns; ts++) {
        ezincnt(ny, hxi, ezi);
        ezsrcnt(ts, ny, npml, bc, ezi);
        dxfield(nx, ny, nz, pml, hy, hz, idx, dx);
        dyfield(nx, ny, nz, pml, hx, hz, idy, dy);
        dzfield(nx, ny, nz, pml, hx, hy, idz, dz);
        incntdy(nx, ny, nz, npml, hxi, dy);
        incntdz(nx, ny, nz, npml, hxi, dz);
        exfield(nx, ny, nz, md, ix, dx, ex);
        eyfield(nx, ny, nz, md, iy, dy, ey);
        ezfield(nx, ny, nz, md, iz, dz, ez);
        fourinc(ts, nf, npml, dt, freq, ezi, ft);
        fourier(ts, nf, nx, ny, nz, dt, freq, ez, ft);
        hxincnt(ny, ezi, hxi);
        hxfield(nx, ny, nz, pml, ey, ez, ihx, hx);
        hyfield(nx, ny, nz, pml, ex, ez, ihy, hy);
        hzfield(nx, ny, nz, pml, ex, ey, ihz, hz);
        incnthx(nx, ny, nz, npml, ezi, hx);
        incnthy(nx, ny, nz, npml, ezi, hy);
    }

    /* calculate the amplitude and phase at each frequency */
    for (int n = 0; n < nf; n++) {
        for (int j = npml-1; j < ny-npml+1; j++) {
            int m = n*ny+j, k = n*nx*ny+nx/2*ny+j;
            amplt[m] = 1/hypotf(ft.rin[n],ft.iin[n]) * hypotf(ft.rpt[k],ft.ipt[k]);
            phase[m] = atan2f(ft.ipt[k],ft.rpt[k]) - atan2f(ft.iin[n],ft.rin[n]);
        }
    }

    float ntime = omp_get_wtime();
    printf("Total compute time on CPU: %.3f s\n", ntime - stime);

    int N = nx/2*ny*nz+ny/2*nz+nz/2;
    for (int i = N-nz/2; i < N-nz/2+50; i++)
        printf("%e\n", ez[i]);
    for (int i = 2*ny; i < 2*ny+(ny-50); i++)
        printf("%e\n", amplt[i]);

    free(pml.fx1);
    free(pml.fx2);
    free(pml.fx3);
    free(pml.fy1);
    free(pml.fy2);
    free(pml.fy3);
    free(pml.fz1);
    free(pml.fz2);
    free(pml.fz3);
    free(pml.gx1);
    free(pml.gx2);
    free(pml.gx3);
    free(pml.gy1);
    free(pml.gy2);
    free(pml.gy3);
    free(pml.gz1);
    free(pml.gz2);
    free(pml.gz3);
    free(ft.rpt);
    free(ft.ipt);
    free(ft.rin);
    free(ft.iin);
    free(md.nax);
    free(md.nay);
    free(md.naz);
    free(md.nbx);
    free(md.nby);
    free(md.nbz);
    free(amplt);
    free(phase);
    free(ezi);
    free(hxi);
    free(idx);
    free(idy);
    free(idz);
    free(ihx);
    free(ihy);
    free(ihz);
    free(dx);
    free(dy);
    free(dz);
    free(ex);
    free(ey);
    free(ez);
    free(ix);
    free(iy);
    free(iz);
    free(hx);
    free(hy);
    free(hz);

    return 0;
}
