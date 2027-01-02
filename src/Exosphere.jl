"""
    Exosphere

Planetary, lunar, and cometary neutral exosphere models, solar EUV attenuation,
charge–neutral plasma interaction kernels, structured neutral grids, and adaptive
cell-averaged box quadrature.
"""
module Exosphere

using LinearAlgebra: cross, norm
using MuladdMacro: @muladd
using PrecompileTools: @compile_workload, @setup_workload
import Random
using Random: AbstractRNG, randn
using StaticArrays: SVector

include("interface.jl")
include("profiles.jl")
include("attenuation.jl")
include("interactions.jl")
include("fields.jl")
include("quadrature.jl")
include("presets.jl")

# Neutral environments
export NeutralPopulation, ExosphereModel
export ExponentialProfile, PowerLawProfile, ChamberlainProfile
export DayNightProfile, PlumeProfile, CompositeProfile
export TabulatedRadialProfile
export CorotationVelocity, RadialOutflowVelocity
export DayNightTemperature

# Queries and attenuation
export neutral_density, neutral_state, photo_attenuation
export ShadowCylinder, OpticalDepth, RayOpticalDepth

# Plasma interactions
export PlasmaState, Photoionization, ElectronImpactIonization
export ResonantChargeExchange, NonResonantChargeExchange
export ElasticCollision, Recombination
export compute_exchange, couple_point!, sample_velocity

# Presets and normalization
export mars_exosphere, venus_exosphere, earth_exosphere
export comet_exosphere, ganymede_exosphere
export UnitScale

if VERSION >= v"1.11.0-DEV.469"
    eval(
        Expr(
            :public,
            # Specialized profiles & atmospheric physics
            :HaserProfile,
            :KineticChamberlainProfile,
            :TimeDependentProfile,
            :species_mass,
            :n_components,
            :local_scale_height,
            :in_shadow,
            :shadow_factor,
            :chapman_function,
            :chamberlain_partition,
            :jeans_escape_flux,
            # Physical rates, empirical fits & kinetic helpers
            :photoionization_rate,
            :charge_exchange_rate,
            :effective_relative_speed,
            :compute_nonresonant_exchange,
            :lindsay_stebbings_cx,
            :voronov_ionization,
            :schunk_nagy_momentum_transfer,
            :collision_probability,
            :particle_charge_exchange_rate,
            :photoionization_creation_weight,
            :charge_exchange_collision,
            :sputtering_flux,
            # Grids, feedback & quadrature
            :GriddedNeutralField,
            :CartesianNeutralGrid,
            :SphericalNeutralGrid,
            :sample_to_grid!,
            :integrate_exosphere_box!,
            :reset_sources!,
            :neutral_sources,
            :neutral_particles,
            :deposit_neutral_particle!,
            :active_particles,
            # Unit scaling & constants
            :to_code_units,
            :from_code_units,
            :strip_units,
            :U_SI,
            :KB_SI,
        )
    )
end

@setup_workload begin
    @compile_workload begin
        ep = HaserProfile(; n0 = 1.0, r0 = 1.0, H = 0.5, power = 0.0)
        _ = ep(1.5, 0.2, 0.0)
        sc = ShadowCylinder(; solar_dir = (1.0, 0.0, 0.0), radius = 1.0)
        _ = shadow_factor(sc, -1.5, 0.0, 0.0)

        pop_o = NeutralPopulation(
            ExponentialProfile(100.0, 1.0, 0.2);
            mass = 16.0,
            temperature = 0.01,
        )
        od_s = OpticalDepth(; cross_sections = (0.05,), chapman = true)
        exo_s = ExosphereModel(pop_o; planet_radius = 1.0, optical_depth = od_s, kB = 1.0)
        n = neutral_density(exo_s, 1.5)
        att = photo_attenuation(exo_s, SVector(1.5, 0.0, 0.0), 1.5)
        _ = photoionization_rate(1.0e-6, n, att)
        _ = charge_exchange_rate(1.0e-18, 1.0, n, 1.0e5)
        sumN = zeros(1)
        sumNA = zeros(1)
        _ = integrate_exosphere_box!(
            sumN, sumNA, exo_s, SVector(1.5, 0.0, 0.0), SVector(0.2, 0.2, 0.2), 0, 1.0,
        )
        ion = PlasmaState(5.0, SVector(-2.0, 0.0, 0.0), 0.1, 16.0)
        ch = (Photoionization(1.0e-6), ResonantChargeExchange(2.0e-3))
        _ = couple_point!(exo_s, SVector(1.5, 0.0, 0.0), ch, ion; species = 1)
    end
end

end # module Exosphere
