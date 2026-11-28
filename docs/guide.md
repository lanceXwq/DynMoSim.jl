# Guide

The details behind the README: the model DynMoSim simulates, how to build caps, composites, exports and 2D data, and what the model deliberately leaves out. Why the code is implemented the way it is, is in `DESIGN.md`. The math is in `derivations/derivations.qmd`.

## Model

Every emission event is independent, and yields at most one localization:

1. **When** — event times are a Poisson process of constant `emis_rate`, so the waiting time between events is exponential. `eventtimes`. The clock starts at the first event, so `locs.t` begins at exactly zero.
2. **Where** — a material coordinate is drawn from the reference shape and pushed forward by the deformation to give the position *at that instant*. `sample_site` + `place`. For a `Composite`, the component is drawn first.
3. **How bright** — the photon count is geometric, from whichever distribution the event's type calls for (see below). `photondist`.
4. **How well localized** — an `AbstractUncertainty` model turns the photon count into a per-axis standard deviation, and the reported position is the truth plus that noise, and plus the blur for a signal event (see below).

The four stages are batched in that order: all event times, then all event types, then all photon counts, then the events that emitted nothing are dropped and the survivors localized.

`nevents` fixes the event count instead of the duration — useful when comparing fits at a matched number of events. It counts *events*, so expect a fraction `1/(1+hτ)` fewer rows.

### Time

Localizations carry the **exact event time**, not a frame index. Since each event yields at most one localization, `t` subsumes anything a frame number would tell you, and frames are recoverable afterwards with `floor.(locs.t ./ period) .+ 1`. If a fitter should only ever see binned time, quantize `t` to the frame center — that is the one place frames would change the data rather than just label it.

### Background

Passing a `Background` adds spurious localizations — the false positives a real pipeline produces from noise, autofluorescence and out-of-focus emitters — drawn uniformly in a `FieldOfView` and flagged in `truth.issignal`.

Background carries its own `meanphotons`, separate from the signal's. Since both share the PSF and uncertainty model, a dimmer background is also a *less precisely localized* one — which is what real false positives look like. Pass `meanphotons(optics)` to make them indistinguishable in brightness.

### Blur

`simulate(...; blur)` displaces each signal event's emitter from its structure point by an isotropic Gaussian of standard deviation `blur` (nm, default 0): the size of the label, and any spread of the same kind that the precision does not account for. It is LocMoFit's fitted `sigma`, and the law is `@eq-blur` in the derivations: each signal localization scatters about its structure point with per-axis variance `precision² + blur²`.

- **What is reported.** The precision column stays the localization's own `σ`, since a real pipeline reports the uncertainty of the position estimate and knows nothing of the label. `truth.position` stays the structure point, so `place(truth.motion, truth.u[i], locs.t[i]) == truth.position[i]` still holds, and `errors(locs, truth)` divided by `sqrt.(precisions(locs) .^ 2 .+ blur^2)` is standard normal on the signal rows. The displaced emitter positions are not stored.
- **Background** rows are not blurred: they have no structure point to be displaced from.
- **Per component.** For a [`Composite`], `blur` may be a tuple with one entry per component, so that a thick ring and a thin cap get different blurs: `simulate(...; blur = (15.0, 5.0))`, LocMoFit's `sigma1`, `sigma2`. Each signal localization is blurred by its own component's entry; one number applies to all components and gives draw for draw the same data as the tuple of equal entries.

### Photon count

With emission a Poisson process at rate `h` running for an `Exponential(τ)` ON period, the photon count marginalizes **exactly** to a geometric distribution:

```text
N | T ~ Poisson(hT),  T ~ Exponential(τ)   ⟹   N ~ Geometric(1/(1+hτ)),  E[N] = hτ
```

The race interpretation makes it obvious: emission and switch-off compete at rates `h` and `1/τ`, and `N` counts the emissions that win before the switch-off. See `derivations/derivations.qmd`.

That marginal puts mass `p = 1/(1+hτ)` on `N = 0`. An event that emits no detected photons leaves nothing to fit, so it is dropped — not as a tunable threshold, but because there is no localization to report. `emis_rate` therefore counts **emission events**, and a fraction `p` of them leave no trace.

The rows that survive follow the law conditioned on `N ≥ 1`:

```text
P(N = n | N ≥ 1) = (1-p)^(n-1) p,   n = 1, 2, ...     mean 1 + hτ
```

So `mean(locs.nphotons)` sits one above `meanphotons(o)`, and `length(locs)` sits a fraction `p` below the number of events.

One consequence worth remembering: the induced spread of `σ = s/√N` is heavy-tailed (Fréchet with shape 2, whose variance diverges), because a rare one- or two-photon event gives an enormous uncertainty. Summarize simulated uncertainties with **medians**, not means.

### Relation to a population of blinking emitters

A constant event rate is the limit of a large pool of fluorophores that each wait in the dark and then emit once. `M` emitters each waiting `Exponential(1/k_on)` before firing once and bleaching give

```text
λ(t) = M · k_on · exp(-k_on · t)
```

which is constant only while `k_on · t ≪ 1` — while the pool is barely touched. Over a longer acquisition the pool depletes and the rate decays; the simulator assumes the sparse regime where it does not.

Because each emitter fires exactly once in that picture, **drawing a fresh position per event is not an approximation** — a fluorophore that emits once is statistically indistinguishable from a position sampled anew. That equivalence is what lets the simulator drop the emitter list for continuous shapes. Where persistent labels do matter, a `PointCloud` of fixed label sites brings them back.

## Spherical caps: `Bend`

A cap is the unit sphere bent by `Bend(kappa)` (κ below; the field `kappa`), the constant-area map (`@eq-bend` in the derivations), implemented as an `AbstractDeformation` acting on material points from `SphereSurface()` — the unit sphere centerd at the origin, so `h = 1 - u_z`. `κ` is dimensionless, `-1 ≤ κ ≤ 1`, and may be a constant or `t -> κ`: `0` is a flat disk of radius 2, `±1` the whole sphere. The apex sits at the origin with outward normal `+z`, and an outer `Similarity` sets the size, orientation and position: with scale `s` and rotation `R`, the cap has area `4π s²`, physical curvature `κ / s`, and outward normal `R * ẑ` at the apex. `rotation(n)` gives the `R` that points that normal along `n`.

```julia
# area 4π·60² nm², flat at t = 0 and about a hemisphere (κ = 1/√2) at t = 10,
# apex at z = 200 nm, tilted 30° about x
cap = Structure(
    SphereSurface(),
    Similarity(scale = 60.0, rot = rotation(SA[1.0, 0, 0], π / 6), shift = SA[0.0, 0, 200])
      ∘ Bend(t -> 0.07t),
)
```

Every material point keeps the area above it, so labels stay uniform on the cap at every curvature. Varying `s` and `κ` in time covers both growth models:

- **constant area** (a flat lattice that curves): fixed `scale`, varying `κ`;
- **constant curvature** (a cap that grows): `scale = t -> s(t)` with `Bend(t -> c * s(t))` for a physical curvature `c`.

Consequences and conventions:

- **Constant event rate.** A cap growing at constant curvature keeps the same total event rate, so it does not gain labels: its label density falls as `1/A(t)`. Time-varying rates were removed from DynMoSim deliberately, so this is accepted rather than fixed.
- **Relation to the fitters.** Simulated ground truth maps one-to-one onto the fitted cap parameters:
  - DynMoFit: this is the constant-area map of `DynMoFit.jl/derivations/derivations.qmd`. Its unit lattice is centerd at `(0, 0, -1)`, so its depth is `-z` where DynMoSim's is `1 - u_z`. Its cap `(κ, scale, normal n, apex a)` is `Similarity(scale = scale, rot = rotation(n), shift = a) ∘ Bend(κ)`.
  - LocMoFit: its `SphericalCap` with scale `s`, half-angle `alpha`, orientation `(theta, phi)` and apex `(x, y, z)` is `Similarity(scale = s, rot = rotation(n), shift = SA[x, y, z]) ∘ Bend(sin(alpha / 2))` with `n = (sin θ cos ϕ, sin θ sin ϕ, cos θ)`: LocMoFit's κ′ = sin(alpha/2) is `Bend`'s κ. For the same material points the two agree point for point, to rounding (checked 2026-11-01 against LocMoFit.jl's `local_points` and `rotmat`, when LocMoFit's κ′ was still tanh(eta): 8e-14 nm over 20 random caps).
## Composite structures: `Composite`

`Composite(structure => weight, ...)` images several structures together. Each keeps its own shape and deformation, so parts can move independently, and receives a share of the signal events. Motion shared by every component, such as drift, is composed into each with `∘`.

```julia
# a ring, and a cap 50 nm above it that bends while the ring stays flat
scr = Composite(
    Structure(Ring(), Similarity(scale = 50.0)) => 0.4,
    Structure(SphereSurface(),
              Similarity(scale = 40.0, shift = SA[0.0, 0, 50]) ∘ Bend(t -> 0.1t)) => 0.6,
)
locs, truth = simulate(scr; emis_rate = 2000.0, t_end = 5.0, optics = optics)

truth.component[i]                 # 1 or 2, or 0 for a spurious localization
truth.motion[truth.component[i]]   # the deformation that placed row i
```

It implements the splitting of `@eq-thinning`: for each signal event, one uniform draw against the normalized cumulative weights picks the component, which then samples and places the event exactly as a `Structure` would. The photon and precision stages never look at the component, so a composite is identical in law to its components simulated at `π_k · emis_rate` and merged.

- **Weights** are fractions of *events*, not label densities: for an equal density, make them proportional to each component's length or area. They are constant, so if a component's size changes over time, its share of events does not.
- **No nesting.** Components must be `Structure`s, not other `Composite`s, so `truth.component[i]` names the deformation that placed row `i` unambiguously. A nested composite can be flattened by multiplying the weights.
- **`Truth`.** `component` is `1` throughout for a plain `Structure` and `0` for background rows. `motion` is the structure's deformation for a `Structure` and a tuple of the components' deformations for a `Composite`.
## Point clouds

`PointCloud` turns a set of discrete labels into a shape. Each event draws one label, with replacement, so every label is localized repeatedly — the clustering of real blinking dyes, which a continuous shape never shows. The labels can be your own points (a fitter's model points, say) or drawn once from a continuous shape, and the deformation moves them like any other shape:

```julia
# eight labels on a 50 nm ring, NPC-like
φ = 2π .* (0:7) ./ 8
npc = Structure(PointCloud([cos.(φ) sin.(φ) zeros(8)]'), Similarity(scale = 50.0))

# 200 fixed labels scattered over a lattice that curves from flat
labels = PointCloud(sample_sites(SphereSurface(), 200))
cap = Structure(labels, Similarity(scale = 40.0) ∘ Bend(t -> 0.1t))

locs, truth = simulate(cap; emis_rate = 2000.0, t_end = 5.0,
    optics = Optics(uncertainty = ShotNoise(120.0), brightness = 1e5, ontime = 0.01))

truth.u                # the label behind each localization
```

For partial labeling, keep a random subset of the points: `PointCloud(pts[:, rand(size(pts, 2)) .< 0.6])`. Point clouds and continuous shapes mix freely in a `Composite`.

## Export

`smaptable(locs)` and `smaptable(truth)` flatten the localizations and their ground truth into column vectors named as in SMAPpy, so downstream tools read simulated and experiment data the same way. Where SMAP and SMAPpy differ, SMAPpy's names win.

- **Names.** Position `x_nm`, `y_nm`, `z_nm`; per-axis precision `x_err_nm`, `y_err_nm`, `z_err_nm` (SMAPpy's rule: every precision is `<quantity>_err_<unit>`); lateral precision `xy_err_nm`, the RMS of the two, which SMAPpy tables carry alongside them (SMAP's `locprecnm`); photons `photons`.
- **Time.** SMAP and SMAPpy tables count `frame`s. The exact event time goes in `time_s`, SMAPpy's name for a time in seconds. Never `t`: SMAPpy's CSV reader maps a column named `t` to `frame`.
- **Truth is its own table.** As in SMAPpy, where the true spots are a second table compared against the localizations, the truth uses the same position names `x_nm`, `y_nm`, `z_nm`, plus `is_signal` and `component`. Row `i` is the truth behind localization `i`, so the two tables join by row; times live in the localization table only.
- **Naming, not compatibility.** The names follow SMAPpy's conventions; exports are not tested against SMAPpy's CSV reader, which is still incomplete.
## 2D data: `project`

Structures, deformations, the field of view and the uncertainty models are 3D only. A 2D dataset is a 3D simulation seen laterally: `project(locs, truth)` drops z from the localizations and the truth, row for row (`project(locs)` and `project(truth)` do one each).

```julia
locs, truth = project(simulate(structure; emis_rate, t_end, optics)...)
```

- **Exact in the model** (`@eq-projection` in the derivations). Event times, types and photon counts do not involve z; each localization's error and blur are independent per axis, so its x and y follow the 2D law of `@eq-blur` with the same lateral precisions; and the background, uniform in the 3D `FieldOfView`, projects to a uniform background in its xy rectangle. The background's density in the plane is `rate` over the rectangle's area: the depth of the field of view does not change it.
- **What is kept.** Positions and precisions keep x and y; times, photon counts, `issignal` and `component` are unchanged. The truth keeps its 3D material coordinates `u` and its `motion`, so `place(truth.motion, truth.u[i], locs.t[i])[1:2] == truth.position[i]` on signal rows. `smaptable` of the projection has no z columns.
## Assumptions

Deliberately not modeled:

- **Blinking kinetics.** Events pick their positions independently of one another and of time. On a continuous shape every event is a fresh draw, so there is no clustering around individual labels. A `PointCloud` of fixed labels does give that clustering — each event draws one label, with replacement, so every label is localized repeatedly — but each label's events still form a memoryless Poisson stream: no on/off correlations, no bleaching.
- **A time-varying emission rate.** `emis_rate` is constant, so pool depletion over a long acquisition is not represented.
- **Labeling efficiency as a separable parameter.** On a continuous shape it folds into the event rate along with the emitter count. With discrete labels, a `PointCloud` of a random subset of the label sites expresses it directly.
- **Frames and time binning.** Time is continuous; there is no camera, no exposure, and no readout dead time. A real acquisition would report which frame an event landed in, not when exactly it happened.
- **Motion blur.** The position is evaluated at a single instant, so the ON time is assumed short compared with any timescale on which the structure moves.
- **Merged emitters.** Two events close in space and time would be fitted as one localization in real data; this is what caps the usable duty cycle in practice.
- **Field-of-view clipping.** The `FieldOfView` places background only; signal localizations outside it are still reported.
- **Detection bias.** Every event that emits at least one photon is detected and localized, however dim, and the reported uncertainty is the true one. Real pipelines miss faint events and misreport their precision.
- **Axial PSF width** is a constant multiple of the lateral one, independent of z.
- **Depth of field.** Every event is imaged however far it is from focus, so a 2D dataset from `project` contains the whole depth of the structure, with lateral precisions that do not depend on z.
