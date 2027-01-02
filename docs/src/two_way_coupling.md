# Charge–Neutral Coupling & Dynamic Neutral Fields

`Exosphere.jl` separates **neutral atmosphere representation** (analytic [`ExosphereModel`](@ref)
or structured `Exosphere.GriddedNeutralField`) from **charge–neutral interaction physics**
([`Photoionization`](@ref), [`ElectronImpactIonization`](@ref), [`ResonantChargeExchange`](@ref),
[`NonResonantChargeExchange`](@ref), [`ElasticCollision`](@ref), [`Recombination`](@ref)), so
the same plasma solver loop works with both static neutral backgrounds and gridded neutral
models that accumulate plasma-to-neutral feedback.

## Analytic Multi-Species Atmospheres

````@example coupling_static
using Exosphere
using StaticArrays: SVector

pop_o = NeutralPopulation(
    DayNightProfile(ExponentialProfile(100.0, 1.0, 0.2); asymmetry = 0.4);
    mass = 16.0,
    velocity = CorotationVelocity((0.0, 0.0, 0.01)),
    temperature = 0.01,
)
pop_h = NeutralPopulation(
    PowerLawProfile(10.0, 1.0, 2.0);
    mass = 1.0,
    temperature = 0.02,
)

exo = ExosphereModel(
    pop_o, pop_h;
    planet_radius = 1.0,
    attenuation = RayOpticalDepth(; cross_sections = (0.05, 0.01), s_max = 6.0),
    kB = 1.0,
)

println("dayside O state  = ", neutral_state(exo, SVector(1.4, 0.0, 0.0); species = 1))
println("nightside O dens = ", round(neutral_density(exo, SVector(-1.4, 0.0, 0.0); species = 1); sigdigits = 4))
````

## Conservative Eulerian Coupling

[`compute_exchange`](@ref) evaluates paired plasma and neutral volumetric source terms
`(dn, dmom, dE)`. [`couple_point!`](@ref) queries the neutral model, evaluates the channels,
accumulates neutral feedback into the model's source buffer when present, and returns the
plasma source:

````@example coupling_twoway
using Exosphere
using StaticArrays: SVector

pop_o = NeutralPopulation(
    ExponentialProfile(100.0, 1.0, 0.5);
    mass = 16.0,
    temperature = 0.01,
)
exo_static = ExosphereModel(pop_o; planet_radius = 1.0, kB = 1.0)

grid = Exosphere.CartesianNeutralGrid((-2.0, -2.0, -2.0), (0.5, 0.5, 0.5), (9, 9, 9))
field = Exosphere.GriddedNeutralField(grid, exo_static; two_way = true)
Exosphere.sample_to_grid!(field, exo_static)

ion = PlasmaState(5.0, SVector(-2.0, 0.3, 0.0), 0.1, 16.0)
channels = (Photoionization(1.0e-5), ResonantChargeExchange(2.0e-3))

Exosphere.reset_sources!(field)
x = SVector(1.37, -0.22, 0.19)
plasma_src = couple_point!(field, x, channels, ion; species = 1)
sbuf = Exosphere.neutral_sources(field)

println("Plasma dn   = ", round(plasma_src.dn; sigdigits = 5))
println("Neutral Σdn = ", round(sum(sbuf.dn); sigdigits = 5))
println("Momentum conservation residual = ", maximum(abs.(plasma_src.dmom + sum(sbuf.dmom))))
````

On nonuniform grids (such as `Exosphere.SphericalNeutralGrid`), pass `source_volume` to
`couple_point!` so that cloud-in-cell deposition conserves volume-integrated totals across
cells of different volumes.

## Kinetic / Hybrid-PIC Coupling

Particle solvers sample local Maxwellian neutral velocities with [`sample_velocity`](@ref),
compute Poisson collision probabilities with `Exosphere.collision_probability` and
`Exosphere.particle_charge_exchange_rate`, and record emitted energetic neutral atoms (ENAs)
via `Exosphere.charge_exchange_collision` and `Exosphere.deposit_neutral_particle!`. Moment
feedback (`two_way = true`) and particle storage (`particle_capacity > 0`) can be enabled
independently on `GriddedNeutralField`:

````@example coupling_pic
using Exosphere
using Random: MersenneTwister
using StaticArrays: SVector

rng = MersenneTwister(7)
grid = Exosphere.CartesianNeutralGrid((-2.0, -2.0, -2.0), (0.5, 0.5, 0.5), (9, 9, 9))
field = Exosphere.GriddedNeutralField(
    grid, 1; masses = (16.0,), two_way = false, particle_capacity = 32, kB = 1.0,
)
fill!(field.n, 50.0)
fill!(field.T, 0.02)

x_p = SVector(1.2, 0.1, 0.0)
v_p = SVector(-3.0, 0.4, 0.0)
v_n = sample_velocity(rng, field, x_p; species = 1)
ev = Exosphere.charge_exchange_collision(x_p, v_p, 16.0, 1.0, v_n, 1)
Exosphere.deposit_neutral_particle!(field, ev.ena)

println("New ion vel   = ", round.(ev.ion_vel; sigdigits = 4))
println("Emitted ENA   = ", ev.ena)
println("Buffered ENAs = ", length(Exosphere.active_particles(Exosphere.neutral_particles(field))))
````

## Ecosystem Integrations

- **`PlasmaPopulations.jl`**: construct `NeutralPopulation` from neutral `Particle`s
  (`NeutralPopulation(Particle("O", 0), profile; ...)` or scaled with `UnitScale`) and
  convert `Population` to [`PlasmaState`](@ref).
- **`Unitful.jl`**: pass physical quantities to radial profile constructors,
  [`UnitScale`](@ref), `Exosphere.to_code_units`, `Exosphere.from_code_units`, and
  `Exosphere.strip_units`.
- **`Adapt.jl` & `Atomix.jl`**: move gridded neutral fields to GPU arrays and enable atomic
  source accumulation on GPU backends.
