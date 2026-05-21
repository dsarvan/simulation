#!/usr/bin/env julia
# File: test41.jl
# Name: D.Saravanan
# Date: 14/03/2025

""" Simulation of a gaussian pulse from a dipole antenna in free space """

import PyPlot as pyplot
using LoopVectorization
using Base:@kwdef
using Printf

pyplot.matplotlib.style.use("classic")
pyplot.matplotlib.style.use("pyplot.mplstyle")
meshgrid(xs, ys) = xs'.+ 0 .*ys, ys.+ 0 .*xs'

const F32Array = Array{Float32}

@kwdef struct Medium
    nax::F32Array
    nay::F32Array
    naz::F32Array
end


function gaussian(ts::Int, t0::Int, sigma::Float32)
    return exp(-0.5*((ts - t0)/sigma)^2)
end


function dxfield(nx::Int, ny::Int, nz::Int, hy::F32Array, hz::F32Array, dx::F32Array)
    """ calculcate the electric flux density Dx """
    @tturbo for k in 2:nz, j in 2:ny, i in 2:nx
        dx[i,j,k] += 0.5 * (hz[i,j,k] - hz[i,j-1,k] - hy[i,j,k] + hy[i,j,k-1])
    end
end


function dyfield(nx::Int, ny::Int, nz::Int, hx::F32Array, hz::F32Array, dy::F32Array)
    """ calculcate the electric flux density Dy """
    @tturbo for k in 2:nz, j in 2:ny, i in 2:nx
        dy[i,j,k] += 0.5 * (hx[i,j,k] - hx[i,j,k-1] - hz[i,j,k] + hz[i-1,j,k])
    end
end


function dzfield(nx::Int, ny::Int, nz::Int, hx::F32Array, hy::F32Array, dz::F32Array)
    """ calculcate the electric flux density Dz """
    @tturbo for k in 2:nz, j in 2:ny, i in 2:nx
        dz[i,j,k] += 0.5 * (hy[i,j,k] - hy[i-1,j,k] - hx[i,j,k] + hx[i,j-1,k])
    end
end


function dzsrcnt(ts::Int, nx::Int, ny::Int, nz::Int, dz::F32Array)
    # put a Gaussian pulse in the middle
    dz[nx÷2+1,ny÷2+1,nz÷2+1] = gaussian(ts, 20, 6.0f0)
end


function exfield(nx::Int, ny::Int, nz::Int, md::Medium, dx::F32Array, ex::F32Array)
    """ calculate the Ex field from Dx """
    @tturbo for k in 1:nz, j in 1:ny, i in 1:nx
        ex[i,j,k] = md.nax[i,j,k] * dx[i,j,k]
    end
end


function eyfield(nx::Int, ny::Int, nz::Int, md::Medium, dy::F32Array, ey::F32Array)
    """ calculate the Ey field from Dy """
    @tturbo for k in 1:nz, j in 1:ny, i in 1:nx
        ey[i,j,k] = md.nay[i,j,k] * dy[i,j,k]
    end
end


function ezfield(nx::Int, ny::Int, nz::Int, md::Medium, dz::F32Array, ez::F32Array)
    """ calculate the Ez field from Dz """
    @tturbo for k in 1:nz, j in 1:ny, i in 1:nx
        ez[i,j,k] = md.naz[i,j,k] * dz[i,j,k]
    end
end


function hxfield(nx::Int, ny::Int, nz::Int, ey::F32Array, ez::F32Array, hx::F32Array)
    """ calculate the Hx field """
    @tturbo for k in 1:nz-1, j in 1:ny-1, i in 1:nx
        hx[i,j,k] += 0.5 * (ey[i,j,k+1] - ey[i,j,k] - ez[i,j+1,k] + ez[i,j,k])
    end
end


function hyfield(nx::Int, ny::Int, nz::Int, ex::F32Array, ez::F32Array, hy::F32Array)
    """ calculate the Hy field """
    @tturbo for k in 1:nz-1, j in 1:ny, i in 1:nx-1
        hy[i,j,k] += 0.5 * (ez[i+1,j,k] - ez[i,j,k] - ex[i,j,k+1] + ex[i,j,k])
    end
end


function hzfield(nx::Int, ny::Int, nz::Int, ex::F32Array, ey::F32Array, hz::F32Array)
    """ calculate the Hz field """
    @tturbo for k in 1:nz, j in 1:ny-1, i in 1:nx-1
        hz[i,j,k] += 0.5 * (ex[i,j+1,k] - ex[i,j,k] - ey[i+1,j,k] + ey[i,j,k])
    end
end


function main()

    nx::Int = 256  # number of grid points
    ny::Int = 256  # number of grid points
    nz::Int = 256  # number of grid points

    ns::Int = 5000  # number of time steps

    dx = zeros(Float32,(nx,ny,nz))
    dy = zeros(Float32,(nx,ny,nz))
    dz = zeros(Float32,(nx,ny,nz))
    ex = zeros(Float32,(nx,ny,nz))
    ey = zeros(Float32,(nx,ny,nz))
    ez = zeros(Float32,(nx,ny,nz))
    hx = zeros(Float32,(nx,ny,nz))
    hy = zeros(Float32,(nx,ny,nz))
    hz = zeros(Float32,(nx,ny,nz))

    md = Medium(
        nax = ones(Float32,(nx,ny,nz)),
        nay = ones(Float32,(nx,ny,nz)),
        naz = ones(Float32,(nx,ny,nz)),
    )

    # specify the dipole
    md.naz[nx÷2+1,ny÷2+1,nz÷2-10+1:nz÷2+10] .= 0.0
    md.naz[nx÷2+1,ny÷2+1,nz÷2+1] = 1.0

    stime = time_ns()

    for ts in map(Int,1:ns)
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
    end

    ntime = time_ns()
    @printf("Total compute time on CPU: %.3f s\n", (ntime - stime)/1e9)

    println(ez[nx÷2+1,ny÷2+1,1:50])
end


if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
