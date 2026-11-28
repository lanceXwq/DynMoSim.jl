# Design notes

Why DynMoSim is implemented the way it is, with the measurements behind each choice. What it simulates and how to use it is in `docs/guide.md`; the math is in `derivations/derivations.qmd`.

## Background: one stream of events (last reviewed 2026-11-01)

Because independent Poisson processes superpose, one stream is drawn at `λ_signal + rate` and each event is labeled signal with probability `λ_signal / (λ_signal + rate)`. That is exact and costs one exponential draw per event instead of two processes and a merge.

## Blur: one draw (last reviewed 2026-11-01)

- **One draw.** The displacement and the localization error are independent Gaussians, so the code draws once with standard deviation `sqrt(σ² + blur²)` per axis instead of twice, which has exactly the same law. A blur therefore uses no extra random numbers: the same seed gives the same events, photons, precisions and truth with or without it, and with `blur = 0` exactly the data it always gave.
- **Per component (2026-11-28).** `blur` can also be a tuple with one entry per component of a `Composite`; the loop then takes the variance of the event's component from a tuple, and one number becomes the tuple of equal variances, so that it takes the same draws as before. Timed on 10⁷ events, three runs each against main, alternating: no blur, a blur on a sphere and a blur on a composite all took the same time within run-to-run noise (0.30–0.51 s on both).
- **Cost.** One `sqrt` per signal localization. At 10⁷ events the time without a blur did not change measurably (0.37–0.41 s before and after, back to back), and with one it was 0.37–0.50 s, with no new allocations.

## Photon count: one draw per event (last reviewed 2026-11-01)

The ON duration never has to be sampled — one draw per event, not two — since the photon count marginalizes exactly to a geometric distribution (`docs/guide.md`, Photon count).

## Spherical caps: rotation, numerics and validation (last reviewed 2026-11-01)

- **`rotation(n)`** is the shortest rotation taking `+z` onto `n`, about `ẑ × n` — the convention of LocMoFit's `rotmat(θ, ϕ)` and DynMoFit's `rotation_matrix(n)`. It goes through Rodrigues with the angle `atan(sin θ, cos θ)`, which stays accurate at both poles; DynMoFit's closed form divides by `1 + n_z`. At `n = -ẑ` the axis is undefined and `+y` is used, matching LocMoFit's `rotmat(π, 0)`.
- **Numerics.**
  - `normalize(randn(...))` can give `|u_z|` a rounding error above 1, which would make `h(2 - κ²h)` slightly negative; `h` is clamped to `[0, 2]`.
  - The azimuth is computed as `(u_x, u_y) / ρ` with `ρ = √(u_x² + u_y²)`, not through the ratio `ρ′/ρ = √((2 - κ²h)/(2 - h))`, which divides by zero at the south pole.
  - At the north pole `ρ′ = 0`, so the undefined direction does not matter. At the south pole the image is the whole rim, and the code takes `φ = 0`.
- **Validation.**
  - A constant `κ` is checked once, in the inner constructor (`ArgumentError`).
  - A time-varying `κ` can only be checked when evaluated, so `place` checks it at every call and throws a `DomainError` from a `@noinline` helper, keeping the hot path small.
  - `Bend` assumes `|u| = 1` and does not check it: applying it to anything other than the unit sphere is meaningless.

## Composite structures: type stability and the random stream (last reviewed 2026-11-01)

- **Type stability.** Components are kept in a `Tuple`, and `_pick` recurses on `Base.tail`, so every branch has a concrete type even when components mix shape and deformation types. Measured at 10⁷ events, a composite takes about 13% longer than a plain `Structure`, with the same number of allocations; the hot loop stays allocation-free.
- **Random stream.** A composite uses one extra uniform per signal event. A plain `Structure` consumes exactly the draws it did before `Composite` existed, so existing seeds reproduce existing data.

## Storage (last reviewed 2026-10-28)

A `LocalizationTable` is a `StructArray` of `Localization`s, but each column is backed by one contiguous `D × N` matrix, viewed through `columnview` as `N` static vectors. The table therefore has both faces at no cost, because they are literally the same bytes:

```julia
locs[i].position       # SVector — stack-allocated, nothing on the heap
locs.position[i]       # the same SVector
positions(locs)        # the D×N matrix itself; parent(locs.position)
```

Iterating rows, iterating the point column, and scanning the raw matrix all allocate zero bytes. Writing through `positions(locs)` is visible in `locs[i]`, since there is only one copy of the data.

`Truth` is stored the same way, so `place(truth.motion, truth.u[i], locs.t[i])` takes static vectors directly. For a `Composite`, `truth.motion` holds one deformation per component: use `truth.motion[truth.component[i]]`.

## Export: no dependency, and copies (last reviewed 2026-11-01)

- **No dependency.** A `NamedTuple` of vectors is a Tables.jl table by definition, so `CSV.write` and `DataFrame` accept it while DynMoSim depends on neither. Julia code downstream does not need it at all: `positions(locs)` and `precisions(locs)` are already the `D×N` matrices the fitters take.
- **Copies.** The columns are fresh vectors (row slices of the `D×N` storage), so editing an exported table never changes the simulation.

## 2D data: copies, and why there is no native 2D (last reviewed 2026-11-01)

- **Copies.** The projection owns its data, so editing it never changes the 3D simulation.
- **Why there is no native 2D.** Shapes and deformations used to take a dimension parameter (`Ring{2}`, `Similarity{2}`, `rotation(θ)`); removed on 2026-10-30, so that 2D data have one source and always match the 3D model a 2D LocMoFit fit uses (the first two coordinates of its model points). 3D output did not change: the same seeds give bit-identical data, checked across every shape, deformation and option.
