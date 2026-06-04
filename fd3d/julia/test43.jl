#!/usr/bin/env julia
# File: test43.jl
# Name: D.Saravanan
# Date: 16/03/2025

""" Simulation of a plane wave pulse striking a frequency-dependent dielectric medium
and implements the discrete Fourier transform analysis """

import PythonPlot as pyplot
using LoopVectorization
using Base:@kwdef
using Printf

pyplot.matplotlib.style.use("classic")
pyplot.matplotlib.style.use("pyplot.mplstyle")
meshgrid(xs, ys) = xs'.+ 0 .*ys, ys.+ 0 .*xs'

const F32Array = Array{Float32}


function surfaceplot(ns::Int, nx::Int, ny::Int, npml::Int, epsr::Float32, naz::F32Array, ez::F32Array)
    axs = pyplot.figure().add_subplot(projection="3d")
    axs.figure.suptitle("FDTD simulation of plane wave striking dielectric material")
    ezmax = max(maximum(abs,ez),1e-12)
    yv, xv = meshgrid(0:ny-1, 0:nx-1)
    medium = (1.0./naz.-1)/max(maximum(1.0./naz.-1),1e-12)
    pmlmsk = ((xv .< npml).|(xv .>= nx-npml).|(yv .< npml).|(yv .>= ny-npml))
    axs.plot_surface(xv, yv, ez, rstride=1, cstride=1, cmap="coolwarm",
                     vmin=-ezmax, vmax=ezmax, alpha=1.0, linewidth=10/nx)
    axs.contourf(xv, yv, medium, levels=[0.5,1.5], offset=0, colors="y", alpha=0.7)
    axs.contourf(xv, yv, pmlmsk, levels=[0.5,1.5], offset=0, colors="k", alpha=0.4)
    axs.text2D(0.1, 0.7, "\$T\$ = $ns", transform=axs.transAxes)
    axs.set(xlim=(0, nx), ylim=(0, ny), zlim=(0, 1))
    axs.set(xlabel=raw"$x\;(cm)$", ylabel=raw"$y\;(cm)$", zlabel=raw"$E_z\;(V/m)$")
    axs.zaxis.set_rotate_label(false); axs.view_init(elev=20.0, azim=45)
    axs.figure.subplots_adjust(bottom=0.1, hspace=0.45)
    axs.figure.savefig("testsurface43.png", dpi=100)
end


function contourplot(ns::Int, nx::Int, ny::Int, npml::Int, epsr::Float32, naz::F32Array, ez::F32Array)
    axs = pyplot.figure(figsize=(8,6)).add_subplot()
    axs.figure.suptitle("FDTD simulation of plane wave striking dielectric material")
    ezmax = max(maximum(abs,ez),1e-12)
    yv, xv = meshgrid(0:ny-1, 0:nx-1)
    medium = (1.0./naz.-1)/max(maximum(1.0./naz.-1),1e-12)
    pmlmsk = ((xv .< npml).|(xv .>= nx-npml).|(yv .< npml).|(yv .>= ny-npml))
    axs.imshow(ez', cmap="coolwarm", vmin=-ezmax, vmax=ezmax, origin="lower",
               extent=[-0.5,nx-0.5,-0.5,ny-0.5], alpha=1.0, aspect="equal")
    axs.contourf(xv, yv, medium, levels=[0.5,1.5], colors="y", alpha=0.7)
    axs.contourf(xv, yv, pmlmsk, levels=[0.5,1.5], colors="k", alpha=0.4)
    axs.set(xlim=(0, nx-1), ylim=(0, ny-1), aspect="equal")
    axs.set(xlabel=raw"$x\;(cm)$", ylabel=raw"$y\;(cm)$")
    axs.figure.subplots_adjust(bottom=0.2, hspace=0.45)
    axs.figure.savefig("testcontour43.png", dpi=100)
end


function amplitudeplot(ns::Int, ny::Int, rgrid::Int, epsr::Float32, sigma::Float32, freq::Float32, amplt::F32Array)
    axs = pyplot.figure(figsize=(8,6)).add_subplot()
    axs.figure.suptitle("The discrete Fourier transform with plane wave as its source")
    axs.plot(range(-ny÷2, ny÷2-1), amplt, color="k", linewidth=1.0)
    axs.set(xlim=(-rgrid+1, rgrid-1), ylim=(0.0, 1.0))
    axs.set(xlabel=raw"$z\;(cm)$", ylabel=raw"$Amplitude$")
    axs.set(xticks=[-rgrid+1, -rgrid÷2, 0, rgrid÷2, rgrid-1])
    axs.text(0.02, 0.95, "\$T\$ = $ns", transform=axs.transAxes)
    axs.text(0.90, 0.95, "\$\\epsilon_r\$ = $epsr", transform=axs.transAxes)
    axs.text(0.02, 0.90, "\$F\$ = $(freq/1e6) \$MHz\$", transform=axs.transAxes)
    axs.text(0.87, 0.90, "\$\\sigma\$ = $sigma \$S/m\$", transform=axs.transAxes)
    axs.figure.subplots_adjust(bottom=0.2, hspace=0.45)
    axs.figure.savefig("testamplitude43.png", dpi=100)
end


@kwdef struct FTrans
    rpt::F32Array
    ipt::F32Array
    rin::F32Array
    iin::F32Array
end


@kwdef struct Medium
    nax::F32Array
    nay::F32Array
    naz::F32Array
    nbx::F32Array
    nby::F32Array
    nbz::F32Array
end


@kwdef struct PMLayer
    fx1::F32Array
    fx2::F32Array
    fx3::F32Array
    fy1::F32Array
    fy2::F32Array
    fy3::F32Array
    fz1::F32Array
    fz2::F32Array
    fz3::F32Array
    gx1::F32Array
    gx2::F32Array
    gx3::F32Array
    gy1::F32Array
    gy2::F32Array
    gy3::F32Array
    gz1::F32Array
    gz2::F32Array
    gz3::F32Array
end


function gaussian(ts::Int, t0::Int, sigma::Float32)
    return exp(-0.5f0*((ts - t0)/sigma)^2)
end


function fourinc(ts::Int, nf::Int, npml::Int, dt::Float32, freq::F32Array, ezi::F32Array, ft::FTrans)
    """ calculate the Fourier transform of input source """
    for n in 1:nf
        ft.rin[n] += cos(freq[n]*2*pi*dt*ts) * ezi[npml]
        ft.iin[n] -= sin(freq[n]*2*pi*dt*ts) * ezi[npml]
    end
end


function fourier(ts::Int, nf::Int, nx::Int, ny::Int, nz::Int, dt::Float32, freq::F32Array, ez::F32Array, ft::FTrans)
    """ calculate the Fourier transform of Ez field """
    for n in 1:nf
        @tturbo for j in 1:ny, i in 1:nx
            ft.rpt[i,j,n] += cos(freq[n]*2*pi*dt*ts) * ez[i,j,nz÷2+1]
            ft.ipt[i,j,n] -= sin(freq[n]*2*pi*dt*ts) * ez[i,j,nz÷2+1]
        end
    end
end


function ezincnt(ny::Int, hxi::F32Array, ezi::F32Array)
    """ calculate the incident Ez """
    @tturbo for j in 2:ny
        ezi[j] += 0.5f0 * (hxi[j-1] - hxi[j])
    end
end


function ezsrcnt(ts::Int, ny::Int, npml::Int, bc::F32Array, ezi::F32Array)
    # absorbing boundary conditions
    ezi[1], bc[1], bc[2] = bc[1], bc[2], ezi[2]
    ezi[ny], bc[4], bc[3] = bc[4], bc[3], ezi[ny-1]
    # put a Gaussian pulse at the low end
    ezi[npml÷2+1] = gaussian(ts, 20, 8.f0)
end


function dxfield(nx::Int, ny::Int, nz::Int, pml::PMLayer, hy::F32Array, hz::F32Array, idx::F32Array, dx::F32Array)
    """ calculcate the electric flux density Dx """
    @tturbo for k in 2:nz, j in 2:ny, i in 2:nx
        idx[i,j,k] += hz[i,j,k] - hz[i,j-1,k] - hy[i,j,k] + hy[i,j,k-1]
        dx[i,j,k] = pml.gy3[j] * pml.gz3[k] * dx[i,j,k] + pml.gy2[j] * pml.gz2[k] * (0.5f0 * (hz[i,j,k] - hz[i,j-1,k] - hy[i,j,k] + hy[i,j,k-1]) + pml.gx1[i] * idx[i,j,k])
    end
end


function dyfield(nx::Int, ny::Int, nz::Int, pml::PMLayer, hx::F32Array, hz::F32Array, idy::F32Array, dy::F32Array)
    """ calculcate the electric flux density Dy """
    @tturbo for k in 2:nz, j in 2:ny, i in 2:nx
        idy[i,j,k] += hx[i,j,k] - hx[i,j,k-1] - hz[i,j,k] + hz[i-1,j,k]
        dy[i,j,k] = pml.gx3[i] * pml.gz3[k] * dy[i,j,k] + pml.gx2[i] * pml.gz2[k] * (0.5f0 * (hx[i,j,k] - hx[i,j,k-1] - hz[i,j,k] + hz[i-1,j,k]) + pml.gy1[j] * idy[i,j,k])
    end
end


function dzfield(nx::Int, ny::Int, nz::Int, pml::PMLayer, hx::F32Array, hy::F32Array, idz::F32Array, dz::F32Array)
    """ calculcate the electric flux density Dz """
    @tturbo for k in 2:nz, j in 2:ny, i in 2:nx
        idz[i,j,k] += hy[i,j,k] - hy[i-1,j,k] - hx[i,j,k] + hx[i,j-1,k]
        dz[i,j,k] = pml.gx3[i] * pml.gy3[j] * dz[i,j,k] + pml.gx2[i] * pml.gy2[j] * (0.5f0 * (hy[i,j,k] - hy[i-1,j,k] - hx[i,j,k] + hx[i,j-1,k]) + pml.gz1[k] * idz[i,j,k])
    end
end


function incntdy(nx::Int, ny::Int, nz::Int, npml::Int, hxi::F32Array, dy::F32Array)
    """ incident Dy values """
    @tturbo for j in npml:ny-npml+1, i in npml:nx-npml+1
        dy[i,j,npml] -= 0.5f0 * hxi[j]
        dy[i,j,nz-npml+1] += 0.5f0 * hxi[j]
    end
end


function incntdz(nx::Int, ny::Int, nz::Int, npml::Int, hxi::F32Array, dz::F32Array)
    """ incident Dz values """
    @tturbo for k in npml:nz-npml+1, i in npml:nx-npml+1
        dz[i,npml,k] += 0.5f0 * hxi[npml-1]
        dz[i,ny-npml+1,k] -= 0.5f0 * hxi[ny-npml+1]
    end
end


function exfield(nx::Int, ny::Int, nz::Int, md::Medium, ix::F32Array, dx::F32Array, ex::F32Array)
    """ calculate the Ex field from Dx """
    @tturbo for k in 1:nz, j in 1:ny, i in 1:nx
        ex[i,j,k] = md.nax[i,j,k] * (dx[i,j,k] - ix[i,j,k])
        ix[i,j,k] += md.nbx[i,j,k] * ex[i,j,k]
    end
end


function eyfield(nx::Int, ny::Int, nz::Int, md::Medium, iy::F32Array, dy::F32Array, ey::F32Array)
    """ calculate the Ey field from Dy """
    @tturbo for k in 1:nz, j in 1:ny, i in 1:nx
        ey[i,j,k] = md.nay[i,j,k] * (dy[i,j,k] - iy[i,j,k])
        iy[i,j,k] += md.nby[i,j,k] * ey[i,j,k]
    end
end


function ezfield(nx::Int, ny::Int, nz::Int, md::Medium, iz::F32Array, dz::F32Array, ez::F32Array)
    """ calculate the Ez field from Dz """
    @tturbo for k in 1:nz, j in 1:ny, i in 1:nx
        ez[i,j,k] = md.naz[i,j,k] * (dz[i,j,k] - iz[i,j,k])
        iz[i,j,k] += md.nbz[i,j,k] * ez[i,j,k]
    end
end


function hxincnt(ny::Int, ezi::F32Array, hxi::F32Array)
    """ calculate the incident Hx """
    @tturbo for j in 1:ny-1
        hxi[j] += 0.5f0 * (ezi[j] - ezi[j+1])
    end
end


function hxfield(nx::Int, ny::Int, nz::Int, pml::PMLayer, ey::F32Array, ez::F32Array, ihx::F32Array, hx::F32Array)
    """ calculate the Hx field """
    @tturbo for k in 1:nz-1, j in 1:ny-1, i in 1:nx
        ihx[i,j,k] += ey[i,j,k+1] - ey[i,j,k] - ez[i,j+1,k] + ez[i,j,k]
        hx[i,j,k] = pml.fy3[j] * pml.fz3[k] * hx[i,j,k] + pml.fy2[j] * pml.fz2[k] * (0.5f0 * (ey[i,j,k+1] - ey[i,j,k] - ez[i,j+1,k] + ez[i,j,k]) + pml.fx1[i] * ihx[i,j,k])
    end
end


function hyfield(nx::Int, ny::Int, nz::Int, pml::PMLayer, ex::F32Array, ez::F32Array, ihy::F32Array, hy::F32Array)
    """ calculate the Hy field """
    @tturbo for k in 1:nz-1, j in 1:ny, i in 1:nx-1
        ihy[i,j,k] += ez[i+1,j,k] - ez[i,j,k] - ex[i,j,k+1] + ex[i,j,k]
        hy[i,j,k] = pml.fx3[i] * pml.fz3[k] * hy[i,j,k] + pml.fx2[i] * pml.fz2[k] * (0.5f0 * (ez[i+1,j,k] - ez[i,j,k] - ex[i,j,k+1] + ex[i,j,k]) + pml.fy1[j] * ihy[i,j,k])
    end
end


function hzfield(nx::Int, ny::Int, nz::Int, pml::PMLayer, ex::F32Array, ey::F32Array, ihz::F32Array, hz::F32Array)
    """ calculate the Hz field """
    @tturbo for k in 1:nz, j in 1:ny-1, i in 1:nx-1
        ihz[i,j,k] += ex[i,j+1,k] - ex[i,j,k] - ey[i+1,j,k] + ey[i,j,k]
        hz[i,j,k] = pml.fx3[i] * pml.fy3[j] * hz[i,j,k] + pml.fx2[i] * pml.fy2[j] * (0.5f0 * (ex[i,j+1,k] - ex[i,j,k] - ey[i+1,j,k] + ey[i,j,k]) + pml.fz1[k] * ihz[i,j,k])
    end
end


function incnthx(nx::Int, ny::Int, nz::Int, npml::Int, ezi::F32Array, hx::F32Array)
    """ incident Hx values """
    @tturbo for k in npml:nz-npml+1, i in npml:nx-npml+1
        hx[i,npml-1,k] += 0.5f0 * ezi[npml]
        hx[i,ny-npml+1,k] -= 0.5f0 * ezi[ny-npml+1]
    end
end


function incnthy(nx::Int, ny::Int, nz::Int, npml::Int, ezi::F32Array, hy::F32Array)
    """ incident Hy values """
    @tturbo for k in npml:nz-npml+1, j in npml:ny-npml+1
        hy[npml-1,j,k] -= 0.5f0 * ezi[j]
        hy[nx-npml+1,j,k] += 0.5f0 * ezi[j]
    end
end


function dielectric(nx::Int, ny::Int, nz::Int, npml::Int, rgrid::Int, dt::Float32, epsr::Float32, sigma::Float32)
    md = Medium(
        nax = fill(1.f0::Float32,(nx,ny,nz)),
        nay = fill(1.f0::Float32,(nx,ny,nz)),
        naz = fill(1.f0::Float32,(nx,ny,nz)),
        nbx = fill(0.f0::Float32,(nx,ny,nz)),
        nby = fill(0.f0::Float32,(nx,ny,nz)),
        nbz = fill(0.f0::Float32,(nx,ny,nz)),
    )
    eps0::Float32 = 8.854f-12  # vacuum permittivity (F/m)
    for k in npml+1:nz-npml, j in npml+1:ny-npml, i in npml+1:nx-npml
        epsn::Float32 = 1.f0
        cond::Float32 = 0.f0
        for n in -1:1, m in -1:1
            x::Float32 = nx/2f0+1-i-1/2f0
            y::Float32 = ny/2f0+1-j+m/3f0
            z::Float32 = nz/2f0+1-k+n/3f0
            d::Float32 = sqrt(x^2 + y^2 + z^2)
            if d <= rgrid
                epsn += (epsr - 1)/9
                cond += sigma/9
            end
        end
        md.nax[i,j,k] = 1/(epsn + cond*dt/eps0)
        md.nbx[i,j,k] = cond*dt/eps0
    end
    for k in npml+1:nz-npml, j in npml+1:ny-npml, i in npml+1:nx-npml
        epsn::Float32 = 1.f0
        cond::Float32 = 0.f0
        for n in -1:1, m in -1:1
            x::Float32 = nx/2f0+1-i+m/3f0
            y::Float32 = ny/2f0+1-j-1/2f0
            z::Float32 = nz/2f0+1-k+n/3f0
            d::Float32 = sqrt(x^2 + y^2 + z^2)
            if d <= rgrid
                epsn += (epsr - 1)/9
                cond += sigma/9
            end
        end
        md.nay[i,j,k] = 1/(epsn + cond*dt/eps0)
        md.nby[i,j,k] = cond*dt/eps0
    end
    for k in npml+1:nz-npml, j in npml+1:ny-npml, i in npml+1:nx-npml
        epsn::Float32 = 1.f0
        cond::Float32 = 0.f0
        for n in -1:1, m in -1:1
            x::Float32 = nx/2f0+1-i+m/3f0
            y::Float32 = ny/2f0+1-j+n/3f0
            z::Float32 = nz/2f0+1-k-1/2f0
            d::Float32 = sqrt(x^2 + y^2 + z^2)
            if d <= rgrid
                epsn += (epsr - 1)/9
                cond += sigma/9
            end
        end
        md.naz[i,j,k] = 1/(epsn + cond*dt/eps0)
        md.nbz[i,j,k] = cond*dt/eps0
    end

    return md
end


function pmlparam(nx::Int, ny::Int, nz::Int, npml::Int, pml::PMLayer)
    """ calculate the perfectly matched layer parameters """
    for n in 1:npml
        xm::Float32 = 0.33f0*((npml-n+1)/npml)^3
        xn::Float32 = 0.33f0*((npml-n+0.5f0)/npml)^3
        pml.fx1[n] = pml.fx1[nx+1-n] = pml.fy1[n] = pml.fy1[ny+1-n] = pml.fz1[n] = pml.fz1[nz+1-n] = xm
        pml.gx1[n] = pml.gx1[nx+1-n] = pml.gy1[n] = pml.gy1[ny+1-n] = pml.gz1[n] = pml.gz1[nz+1-n] = xn
        pml.fx2[n] = pml.fx2[nx+1-n] = pml.fy2[n] = pml.fy2[ny+1-n] = pml.fz2[n] = pml.fz2[nz+1-n] = 1/(1+xn)
        pml.gx2[n] = pml.gx2[nx+1-n] = pml.gy2[n] = pml.gy2[ny+1-n] = pml.gz2[n] = pml.gz2[nz+1-n] = 1/(1+xm)
        pml.fx3[n] = pml.fx3[nx+1-n] = pml.fy3[n] = pml.fy3[ny+1-n] = pml.fz3[n] = pml.fz3[nz+1-n] = (1-xn)/(1+xn)
        pml.gx3[n] = pml.gx3[nx+1-n] = pml.gy3[n] = pml.gy3[ny+1-n] = pml.gz3[n] = pml.gz3[nz+1-n] = (1-xm)/(1+xm)
    end
end


function main()

    nx::Int = 256  # number of grid points
    ny::Int = 256  # number of grid points
    nz::Int = 256  # number of grid points

    ns::Int = 5000  # number of time steps

    ezi = zeros(Float32,ny)
    hxi = zeros(Float32,ny)

    dx = zeros(Float32,(nx,ny,nz))
    dy = zeros(Float32,(nx,ny,nz))
    dz = zeros(Float32,(nx,ny,nz))
    ex = zeros(Float32,(nx,ny,nz))
    ey = zeros(Float32,(nx,ny,nz))
    ez = zeros(Float32,(nx,ny,nz))
    ix = zeros(Float32,(nx,ny,nz))
    iy = zeros(Float32,(nx,ny,nz))
    iz = zeros(Float32,(nx,ny,nz))
    hx = zeros(Float32,(nx,ny,nz))
    hy = zeros(Float32,(nx,ny,nz))
    hz = zeros(Float32,(nx,ny,nz))

    idx = zeros(Float32,(nx,ny,nz))
    idy = zeros(Float32,(nx,ny,nz))
    idz = zeros(Float32,(nx,ny,nz))
    ihx = zeros(Float32,(nx,ny,nz))
    ihy = zeros(Float32,(nx,ny,nz))
    ihz = zeros(Float32,(nx,ny,nz))

    bc = zeros(Float32,4)

    pml = PMLayer(
        fx1 = fill(0.f0::Float32,nx),
        fx2 = fill(1.f0::Float32,nx),
        fx3 = fill(1.f0::Float32,nx),
        fy1 = fill(0.f0::Float32,ny),
        fy2 = fill(1.f0::Float32,ny),
        fy3 = fill(1.f0::Float32,ny),
        fz1 = fill(0.f0::Float32,nz),
        fz2 = fill(1.f0::Float32,nz),
        fz3 = fill(1.f0::Float32,nz),
        gx1 = fill(0.f0::Float32,nx),
        gx2 = fill(1.f0::Float32,nx),
        gx3 = fill(1.f0::Float32,nx),
        gy1 = fill(0.f0::Float32,ny),
        gy2 = fill(1.f0::Float32,ny),
        gy3 = fill(1.f0::Float32,ny),
        gz1 = fill(0.f0::Float32,nz),
        gz2 = fill(1.f0::Float32,nz),
        gz3 = fill(1.f0::Float32,nz),
    )

    npml::Int = 8  # pml thickness
    pmlparam(nx, ny, nz, npml, pml)

    ds::Float32 = 0.01f0  # spatial step (m)
    dt::Float32 = ds/6.f8  # time step (s)
    epsr::Float32 = 30.f0  # relative permittivity
    sigma::Float32 = 0.3f0  # conductivity (S/m)
    radius::Float32 = 0.1f0  # sphere radius (m)
    rgrid::Int = round(radius/ds)  # radius in FDTD grid cell units
    md::Medium = dielectric(nx, ny, nz, npml, rgrid, dt, epsr, sigma)

    # frequency 50 MHz, 200 MHz, 500 MHz
    freq = Float32[50f6, 200f6, 500f6]
    nf::Int = length(freq)  # number of frequencies

    ft = FTrans(
        rpt = zeros(Float32,(nx,ny,nf)),
        ipt = zeros(Float32,(nx,ny,nf)),
        rin = zeros(Float32,nf),
        iin = zeros(Float32,nf),
    )

    amplt = zeros(Float32,(nf,ny))
    phase = zeros(Float32,(nf,ny))

    stime = time_ns()

    for ts in map(Int,1:ns)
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
    end

    # calculate the amplitude and phase at each frequency
    for j in npml:ny-npml+1, n in 1:nf
        m = CartesianIndex(n,j); k = CartesianIndex(nx÷2+1,j,n)
        amplt[m] = 1/hypot(ft.rin[n],ft.iin[n]) * hypot(ft.rpt[k],ft.ipt[k])
        phase[m] = atan(ft.ipt[k],ft.rpt[k]) - atan(ft.iin[n],ft.rin[n])
    end

    ntime = time_ns()
    @printf("Total compute time on CPU: %.3f s\n", (ntime - stime)/1e9)

    println(ez[nx÷2+1,ny÷2+1,1:50])
    println(amplt[3,:][1:ny-50])

    surfaceplot(ns, nx, ny, npml, epsr, md.naz[:,:,nz÷2+1], ez[:,:,nz÷2+1])
    contourplot(ns, nx, ny, npml, epsr, md.naz[:,:,nz÷2+1], ez[:,:,nz÷2+1])
    amplitudeplot(ns, ny, rgrid, epsr, sigma, freq[3], amplt[3,:])
end


if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
