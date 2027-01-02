```@raw html
---
layout: home

hero:
  name: "Exosphere.jl"
  text: "Neutral Exospheres & EUV Attenuation"
  tagline: "Planetary neutral exosphere models, solar EUV attenuation, conservative ion–neutral coupling, and cell-averaged box quadrature."
  actions:
    - theme: brand
      text: Getting Started
      link: /getting_started
    - theme: alt
      text: Profiles & Attenuation
      link: /physics
    - theme: alt
      text: API Reference
      link: /api

features:
  - title: Planetary & Cometary Profiles
    details: Exponential, power-law, Chamberlain, Haser, day–night, plume, composite, tabulated, and time-dependent neutral density profiles with bulk velocity and temperature fields.
  - title: Solar EUV Attenuation
    details: Cylindrical shadowing, optical depth with Smith & Smith (1972) Chapman grazing-incidence transmission, and 3D line-of-sight ray optical depth.
  - title: Conservative Plasma–Neutral Coupling
    details: Photoionization, electron-impact ionization, resonant and non-resonant charge exchange, elastic collisions, recombination, empirical cross-section fits, and native velocity sampling.
  - title: Gridded Fields & Box Quadrature
    details: Structured Cartesian and spherical neutral fields with conservative feedback deposition, plus adaptive octree box quadrature near planetary boundaries.
---
```

# Overview

**Exosphere.jl** models neutral atmospheres and their interactions with plasma around
planets, moons, and comets for space and planetary plasma simulations.

## Quick Example

````@example index_quick
using Exosphere
using StaticArrays: SVector

# Illustrative Mars exosphere in SI units (cold O, hot O, H)
mars = mars_exosphere()

# 400 km above the subsolar surface [m]
x = SVector(3.39e6 + 400e3, 0.0, 0.0)
n_tot = neutral_density(mars, x)
n_O = neutral_density(mars, x; species = 1)
atten = photo_attenuation(mars, x)
q_photo = Exosphere.photoionization_rate(2.0e-7, n_O, atten)

println("n_tot   = ", round(n_tot; sigdigits = 4), " m^-3")
println("n_O     = ", round(n_O; sigdigits = 4), " m^-3")
println("atten   = ", round(atten; sigdigits = 4))
println("q_photo = ", round(q_photo; sigdigits = 4), " m^-3 s^-1")
````
