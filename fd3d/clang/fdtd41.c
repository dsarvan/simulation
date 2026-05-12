/* File: fd3d_4_1.c
 * Name: D.Saravanan
 * Date: 28/01/2022
 * Simulation of a gaussian pulse from a dipole antenna in free space
*/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>


typedef struct {
    double *nax;
    double *nay;
    double *naz;
} Medium;


double gaussian(int ts, int t0, double sigma) {
    return exp(-0.5*(ts - t0)/sigma*(ts - t0)/sigma);
}


void dxfield(int nx, int ny, int nz, double *hy, double *hz, double *dx) {
    /* calculate the electric flux density Dx */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for collapse(3)
    for (int i = 1; i < nx; i++) {
        for (int j = 1; j < ny; j++) {
            for (int k = 1; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                dx[n] += 0.5 * (hz[n] - hz[n-sy] - hy[n] + hy[n-sz]);
            }
        }
    }
}


void dyfield(int nx, int ny, int nz, double *hx, double *hz, double *dy) {
    /* calculate the electric flux density Dy */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for collapse(3)
    for (int i = 1; i < nx; i++) {
        for (int j = 1; j < ny; j++) {
            for (int k = 1; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                dy[n] += 0.5 * (hx[n] - hx[n-sz] - hz[n] + hz[n-sx]);
            }
        }
    }
}


void dzfield(int ts, int nx, int ny, int nz, double *hx, double *hy, double *dz) {
    /* calculate the electric flux density Dz */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for collapse(3)
    for (int i = 1; i < nx; i++) {
        for (int j = 1; j < ny; j++) {
            for (int k = 1; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                dz[n] += 0.5 * (hy[n] - hy[n-sx] - hx[n] + hx[n-sy]);
            }
        }
    }
    /* put a Gaussian pulse in the middle */
    dz[nx/2*sx+ny/2*sy+nz/2*sz] = gaussian(ts, 20, 6.0);
}


void exfield(int nx, int ny, int nz, Medium md, double *dx, double *ex) {
    /* calculate the Ex field from Dx */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for collapse(3)
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                ex[n] = md.nax[n] * dx[n];
            }
        }
    }
}


void eyfield(int nx, int ny, int nz, Medium md, double *dy, double *ey) {
    /* calculate the Ey field from Dy */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for collapse(3)
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                ey[n] = md.nay[n] * dy[n];
            }
        }
    }
}


void ezfield(int nx, int ny, int nz, Medium md, double *dz, double *ez) {
    /* calculate the Ez field from Dz */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for collapse(3)
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                ez[n] = md.naz[n] * dz[n];
            }
        }
    }
}


void hxfield(int nx, int ny, int nz, double *ey, double *ez, double *hx) {
    /* calculate the Hx field */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for collapse(3)
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny-1; j++) {
            for (int k = 0; k < nz-1; k++) {
                int n = i*sx+j*sy+k*sz;
                hx[n] += 0.5 * (ey[n+sz] - ey[n] - ez[n+sy] + ez[n]);
            }
        }
    }
}


void hyfield(int nx, int ny, int nz, double *ex, double *ez, double *hy) {
    /* calculate the Hy field */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for collapse(3)
    for (int i = 0; i < nx-1; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz-1; k++) {
                int n = i*sx+j*sy+k*sz;
                hy[n] += 0.5 * (ez[n+sx] - ez[n] - ex[n+sz] + ex[n]);
            }
        }
    }
}


void hzfield(int nx, int ny, int nz, double *ex, double *ey, double *hz) {
    /* calculate the Hz field */
    const int sx = ny*nz, sy = nz, sz = 1;
    #pragma omp parallel for collapse(3)
    for (int i = 0; i < nx-1; i++) {
        for (int j = 0; j < ny-1; j++) {
            for (int k = 0; k < nz; k++) {
                int n = i*sx+j*sy+k*sz;
                hz[n] += 0.5 * (ex[n+sy] - ex[n] - ey[n+sx] + ey[n]);
            }
        }
    }
}


int main() {

    int nx = 100;  /* number of grid points */
    int ny = 100;  /* number of grid points */
    int nz = 100;  /* number of grid points */

    int ns = 120;  /* number of time steps */

    double *dx = malloc(nx*ny*nz*sizeof(*dx));
    double *dy = malloc(nx*ny*nz*sizeof(*dy));
    double *dz = malloc(nx*ny*nz*sizeof(*dz));
    double *ex = malloc(nx*ny*nz*sizeof(*ex));
    double *ey = malloc(nx*ny*nz*sizeof(*ey));
    double *ez = malloc(nx*ny*nz*sizeof(*ez));
    double *hx = malloc(nx*ny*nz*sizeof(*hx));
    double *hy = malloc(nx*ny*nz*sizeof(*hy));
    double *hz = malloc(nx*ny*nz*sizeof(*hz));

    for (int i = 0; i < nx*ny*nz; i++) {
        dx[i] = 0.0;
        dy[i] = 0.0;
        dz[i] = 0.0;
        ex[i] = 0.0;
        ey[i] = 0.0;
        ez[i] = 0.0;
        hx[i] = 0.0;
        hy[i] = 0.0;
        hz[i] = 0.0;
    }

    Medium md;
    md.nax = malloc(nx*ny*nz*sizeof(*md.nax));
    md.nay = malloc(nx*ny*nz*sizeof(*md.nay));
    md.naz = malloc(nx*ny*nz*sizeof(*md.naz));

    for (int i = 0; i < nx*ny*nz; i++) {
        md.nax[i] = 1.0;
        md.nay[i] = 1.0;
        md.naz[i] = 1.0;
    }

    /* specify the dipole */
    int N = nx/2*ny*nz+ny/2*nz+nz/2;
    for (int i = N-10; i < N+10; md.naz[i] = 0.0, i++);
    md.naz[nx/2*ny*nz+ny/2*nz+nz/2] = 1.0;

    for (int ts = 1; ts <= ns; ts++) {
        dxfield(nx, ny, nz, hy, hz, dx);
        dyfield(nx, ny, nz, hx, hz, dy);
        dzfield(ts, nx, ny, nz, hx, hy, dz);
        exfield(nx, ny, nz, md, dx, ex);
        eyfield(nx, ny, nz, md, dy, ey);
        ezfield(nx, ny, nz, md, dz, ez);
        hxfield(nx, ny, nz, ey, ez, hx);
        hyfield(nx, ny, nz, ex, ez, hy);
        hzfield(nx, ny, nz, ex, ey, hz);
    }

    for (int i = N-nz/2; i < N-nz/2+50; i++)
        printf("%e\n", ez[i]);

    free(md.nax);
    free(md.nay);
    free(md.naz);
    free(dx);
    free(dy);
    free(dz);
    free(ex);
    free(ey);
    free(ez);
    free(hx);
    free(hy);
    free(hz);

    return 0;
}
