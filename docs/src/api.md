# API Reference

## Package Overview

```@docs
Exosphere
```

## Neutral Environments & Profiles

```@docs
NeutralPopulation
ExosphereModel
ExponentialProfile
PowerLawProfile
ChamberlainProfile
DayNightProfile
PlumeProfile
CompositeProfile
TabulatedRadialProfile
CorotationVelocity
RadialOutflowVelocity
DayNightTemperature
```

## Queries & EUV Attenuation

```@docs
neutral_density
neutral_state
photo_attenuation
ShadowCylinder
OpticalDepth
RayOpticalDepth
```

## Plasma Interactions & Velocity Sampling

```@docs
PlasmaState
Photoionization
ElectronImpactIonization
ResonantChargeExchange
NonResonantChargeExchange
ElasticCollision
Recombination
compute_exchange
couple_point!
sample_velocity
```

## Planetary & Cometary Presets

```@docs
mars_exosphere
venus_exosphere
earth_exosphere
comet_exosphere
ganymede_exosphere
UnitScale
```

## Qualified Public API

The symbols below are public (not exported) and accessed as `Exosphere.<name>`.

### Specialized Profiles, Physics & Queries

```@docs
Exosphere.HaserProfile
Exosphere.KineticChamberlainProfile
Exosphere.TimeDependentProfile
Exosphere.species_mass
Exosphere.n_components
Exosphere.local_scale_height
Exosphere.in_shadow
Exosphere.shadow_factor
Exosphere.chapman_function
Exosphere.chamberlain_partition
Exosphere.jeans_escape_flux
```

### Rates, Empirical Fits & Kinetic Helpers

```@docs
Exosphere.photoionization_rate
Exosphere.charge_exchange_rate
Exosphere.effective_relative_speed
Exosphere.compute_nonresonant_exchange
Exosphere.lindsay_stebbings_cx
Exosphere.voronov_ionization
Exosphere.schunk_nagy_momentum_transfer
Exosphere.collision_probability
Exosphere.particle_charge_exchange_rate
Exosphere.photoionization_creation_weight
Exosphere.charge_exchange_collision
Exosphere.sputtering_flux
```

### Structured Grids, Feedback & Quadrature

```@docs
Exosphere.CartesianNeutralGrid
Exosphere.SphericalNeutralGrid
Exosphere.GriddedNeutralField
Exosphere.sample_to_grid!
Exosphere.reset_sources!
Exosphere.neutral_sources
Exosphere.neutral_particles
Exosphere.deposit_neutral_particle!
Exosphere.active_particles
Exosphere.integrate_exosphere_box!
```

### Unit Conversion & Constants

```@docs
Exosphere.to_code_units
Exosphere.from_code_units
Exosphere.strip_units
Exosphere.U_SI
Exosphere.KB_SI
```
