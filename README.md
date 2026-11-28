# DynMoSim

[![Build Status](https://github.com/lancexwq/DynMoSim.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/lancexwq/DynMoSim.jl/actions/workflows/CI.yml?query=branch%3Amain)

> [!WARNING]
> DynMoSim is not for production: it produces proof-of-concept test data for LocMoFit and DynMoFit, and its API may change without notice.

## Overview

DynMoSim simulates single-molecule localization microscopy (SMLM) data. What makes it different from other SMLM simulators is that the structure is allowed to **move** — a sphere whose center translates and whose radius grows, say.

### Building blocks

- **Shapes**: `SphereSurface`, `Ball`, `Ring`, `LineSegment`, `PointCloud` (wrap your own `3×N` matrix). Orientation is the deformation's job, so shapes sit in the xy-plane and `Similarity`'s `rot` turns them.
- **Deformations**: `Static`, `Similarity` (scale/rotate/translate, each constant or `t -> ...`), `Drift`, `Bend` (unit sphere → constant-area spherical cap of dimensionless curvature `kappa`), `Composed` (via `∘`), plus `rotation` helpers — `rotation(n)` points a structure's `+z` along a normal `n`
- **Structures**: `Structure` (a shape and its deformation), `Composite` (several structures, each with its own deformation and share of the events)
- **Events**: `eventtimes` at a constant rate, over either a `t_end` or a fixed count
- **Background**: `Background` + `FieldOfView` for spurious localizations, with their own photon budget
- **Blur**: `simulate(...; blur)`, an isotropic Gaussian displacement of each signal emitter from the structure (the label's size; LocMoFit's `sigma`), one for all components or one per component of a composite
- **Uncertainty**: `ShotNoise` (Cramér–Rao, `s/√n`), `StallingaRieger` and `GaussianMask` (both with background and pixelation)
- **2D data**: everything is simulated in 3D; `project(locs, truth)` drops z for a 2D dataset
- **Export**: `smaptable` — flat columns with SMAPpy's names (`x_nm`, `xy_err_nm`, `photons`, `time_s`, …) that `CSV.write` or `DataFrame` take directly; the truth exports as its own table

Any model field accepts either a constant or a function of time, resolved by `at(p, t)`. Structs are parametric on those field types so the call inlines; the whole pipeline is type-stable and simulates 10⁷ events in about 0.4 s (M1 Pro).

## Installation

DynMoSim is not registered. Install it from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/lanceXwq/DynMoSim.jl")
```

## Example

```julia
using DynMoSim, StaticArrays

# a sphere growing from 100 nm at 20 nm/s, drifting along x at 10 nm/s
sphere = Structure(
    SphereSurface(),
    Similarity(scale = t -> 100 + 20t, shift = t -> SA[10t, 0.0, 0.0]),
)

locs, truth = simulate(sphere;
    emis_rate = 2000.0,                                   # emission events per second
    t_end     = 10.0,                                     # acquisition length, s
    optics    = Optics(uncertainty = ShotNoise(120.0), # PSF width, nm
                       brightness  = 1e5,                 # h, detected photons/s
                       ontime      = 0.01),               # τ, mean ON duration
    background = Background(rate = 200.0,                 # spurious events/s
                            meanphotons = 40.0,           # dimmer than the signal
        fov = FieldOfView(SA[-400.0,-400,-400], SA[400.0,400,400])),
)

locs[i]                # a Localization, static-vector fields, built on the stack
locs.position[i]       # that point as an SVector
positions(locs)        # the underlying contiguous 3×N matrix — same bytes
locs.nphotons          # photons behind each localization

truth.position[i]      # noise-free position, aligned element-for-element
truth.issignal         # false for a spurious localization
truth.component        # which part of a Composite it came from (0 for spurious)
nbackground(truth)     # how many spurious ones there were
errors(locs, truth) ./ precisions(locs)   # standardized residuals ~ N(0,1)

smaptable(locs)        # flat columns with SMAPpy's names, e.g. for CSV.write
smaptable(truth)       # the ground truth as its own table, row-aligned
```

Pass `nevents = 20_000` in place of `t_end` to fix the event count and let the duration float.

## Documentation

- `docs/guide.md` — the model and its assumptions, the blur, spherical caps, composite structures, point clouds, export and 2D data, with examples.
- `DESIGN.md` — why the code is implemented the way it is.

## License

MIT; see `LICENSE`.
