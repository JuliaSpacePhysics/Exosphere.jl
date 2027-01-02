# Getting Started

## Installation

```julia
using Pkg
Pkg.add("Exosphere")
```

## Coordinate & Unit Conventions

- **SI by default**: lengths in `m`, densities in `m⁻³`, velocities in `m/s`, masses in `kg`,
  temperatures in `K`, cross sections in `m²`, and frequencies in `s⁻¹`.
- **Normalized simulation units**: define a [`UnitScale`](@ref) with reference
  `(length, density, velocity, mass)` (giving `t0 = L0 / v0` and `T0 = m0 * v0^2`). Pass
  `scale` to planetary presets, or pass `kB = 1` when building custom normalized
  [`ExosphereModel`](@ref) / `GriddedNeutralField` instances.
- **Planet-centered vectors**: `solar_dir` points **toward the Sun** (`+x` by default).
  Points with $\mathbf{x} \cdot \hat{\mathbf{s}} > 0$ are on the dayside; points with
  $\mathbf{x} \cdot \hat{\mathbf{s}} < 0$ are on the nightside.
- **Surface cutoff**: single-component radial profiles clamp $n(r) = n_0$ for $r \le r_0$,
  whereas [`ExosphereModel`](@ref) returns `0` inside `planet_radius`.

## Walkthrough

The example below builds a two-component normalized exosphere (`O` exponential + `H`
power-law) with Chapman EUV attenuation, evaluates densities and plasma sources, and
integrates the neutral column over an exterior 3D box:

````@example getting_started
using Exosphere
using StaticArrays: SVector

pop_o = NeutralPopulation(
    ExponentialProfile(100.0, 1.0, 0.2);
    mass = 16.0,
    temperature = 0.01,
)
pop_h = NeutralPopulation(
    PowerLawProfile(10.0, 1.0, 2.0);
    mass = 1.0,
    temperature = 0.01,
)
od = OpticalDepth(;
    cross_sections = (0.05, 0.01),
    solar_dir = (1.0, 0.0, 0.0),
    chapman = true,
)
exo = ExosphereModel(
    pop_o, pop_h;
    planet_radius = 1.0,
    optical_depth = od,
    inner_radius = 1.0,
    kB = 1.0,
)

x = SVector(1.5, 0.0, 0.0)
n_tot = neutral_density(exo, x)
atten = photo_attenuation(exo, x)
q_photo = Exosphere.photoionization_rate(1.0e-6, n_tot, atten)

sumN = zeros(Exosphere.n_components(exo))
sumNA = zeros(Exosphere.n_components(exo))
vol = Exosphere.integrate_exosphere_box!(sumN, sumNA, exo, x, SVector(0.2, 0.2, 0.2), 0, 1.0)

println("n_tot   = ", round(n_tot; sigdigits = 4))
println("atten   = ", round(atten; sigdigits = 4))
println("q_photo = ", round(q_photo; sigdigits = 4))
println("vol     = ", round(vol; sigdigits = 4))
println("sumN    = ", round.(sumN; sigdigits = 4))
println("sumNA   = ", round.(sumNA; sigdigits = 4))
````
