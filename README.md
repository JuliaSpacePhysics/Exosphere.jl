# Exosphere.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://juliaspacephysics.github.io/Exosphere.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://juliaspacephysics.github.io/Exosphere.jl/dev)
[![CI](https://github.com/JuliaSpacePhysics/Exosphere.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaSpacePhysics/Exosphere.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaSpacePhysics/Exosphere.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaSpacePhysics/Exosphere.jl)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Exosphere.jl** models neutral atmospheres and their interactions with plasma around planets, moons, and comets.

Use it to evaluate neutral density, bulk flow, and temperature; compute solar EUV attenuation; calculate conservative ion–neutral mass, momentum, and energy exchange; sample neutral velocities for particle simulations; or couple a plasma solver to a gridded neutral field.

## Quick Start

```julia
using Exosphere
using StaticArrays: SVector

mars = mars_exosphere()

# 400 km above the subsolar surface [m]
x = SVector(3.39e6 + 400e3, 0.0, 0.0)

n_O = neutral_density(mars, x; species = 1)
atten = photo_attenuation(mars, x)
production = Exosphere.photoionization_rate(2e-7, n_O, atten)  # [m⁻³ s⁻¹]
```

### Custom Atmosphere & Plasma Coupling

```julia
using Exosphere
using StaticArrays: SVector

# Build a custom neutral atmosphere in SI units (m, m⁻³, K, kg)
m_O = 15.999 * Exosphere.U_SI
pop_O = NeutralPopulation(
    DayNightProfile(ExponentialProfile(5.8e14, 3.39e6, 1.06e4); asymmetry = 0.3);
    mass = m_O,
    velocity = CorotationVelocity((0.0, 0.0, 7.09e-5)),
    temperature = 200.0,
)
exo = ExosphereModel(
    pop_O;
    planet_radius = 3.39e6,
    optical_depth = OpticalDepth(; cross_sections = (1e-21,), chapman = true),
)

# Evaluate conservative plasma sources from photoionization + charge exchange
x = SVector(3.39e6 + 400e3, 0.0, 0.0)
ion = PlasmaState(5e6, SVector(-2e5, 0.0, 0.0), 1e5, m_O)
channels = (
    Photoionization(2e-7),
    ResonantChargeExchange(Exosphere.lindsay_stebbings_cx(:O_O)),
)
plasma_src = couple_point!(exo, x, channels, ion; species = 1)

# Sample a local neutral velocity for kinetic / hybrid-PIC collisions
v_neutral = sample_velocity(exo, x; species = 1)
```

## Presets

Presets return illustrative SI models (`scale = nothing`) or normalized models when passed a `UnitScale`:

| Preset | Components | Attenuation |
|---|---|---|
| `mars_exosphere()` | Cold `O` (200 K), hot `O` (4000 K, illustrative), Chamberlain `H` (250 K) | Chapman optical depth |
| `venus_exosphere()` | `CO2` (180 K), day–night `O` (300/120 K) | Chapman optical depth |
| `earth_exosphere()` | Day–night Chamberlain `H` (1000 K), `O` (900 K) | Cylindrical shadow |
| `comet_exosphere()` | Radial-outflow Haser `H2O` (100 K) | None |
| `ganymede_exosphere()` | `O2` (120 K), day–night `H2O` (150/80 K) | Cylindrical shadow |

## Conventions

- **SI by default**: lengths in `m`, densities in `m⁻³`, velocities in `m/s`, masses in `kg`, temperatures in `K`, cross sections in `m²`, frequencies in `s⁻¹`.
- **Normalized simulation units**: construct a `UnitScale(; length, density, velocity, mass)` (derived scales `t0 = L0 / v0`, `T0 = m0 * v0^2`) and pass `kB = 1` on custom normalized models (presets accept `scale = ...` directly).
- **Planet-centered coordinates**: `solar_dir` points **toward the Sun** (`+x` by default). Density is zero inside `planet_radius`.
- **Optional ecosystem integrations**:
  - `Unitful.jl`: pass physical quantities to profile constructors, `UnitScale`, and rate formulas.
  - `PlasmaPopulations.jl`: construct `NeutralPopulation` from neutral `Particle`s and convert `Population` to `PlasmaState`.

## Documentation

See the [documentation](https://juliaspacephysics.github.io/Exosphere.jl/stable) for guides on:

- [Profiles & EUV Attenuation](https://juliaspacephysics.github.io/Exosphere.jl/stable/physics)
- [Fluid, Gridded & Particle Coupling](https://juliaspacephysics.github.io/Exosphere.jl/stable/two_way_coupling)
- [Cell-Averaged Box Quadrature](https://juliaspacephysics.github.io/Exosphere.jl/stable/quadrature_coupling)
- [API Reference](https://juliaspacephysics.github.io/Exosphere.jl/stable/api)

## Installation

```julia
using Pkg
Pkg.add("Exosphere")
```

## License

`Exosphere.jl` is licensed under the [MIT License](LICENSE).
