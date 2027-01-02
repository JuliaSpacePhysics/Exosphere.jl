module ExospherePlasmaPopulationsExt

import Exosphere
using Exosphere: AbstractNeutralModel, AbstractNeutralProfile, E_SI, KB_SI,
    NeutralPopulation, PlasmaState, UnitScale, _model_kb, neutral_state, species_mass
import PlasmaPopulations as PP
using StaticArrays: SVector

# ------------------------------------------------------------------------------
# PlasmaPopulations.Particle -> Exosphere.NeutralPopulation
# ------------------------------------------------------------------------------

function Exosphere.NeutralPopulation(
        p::PP.Particle, profile::AbstractNeutralProfile; kw...,
    )
    iszero(p.q) || throw(
        ArgumentError("NeutralPopulation(p::PlasmaPopulations.Particle, ...) requires q == 0 (got q = $(p.q))")
    )
    return NeutralPopulation(profile; mass = p.m, kw...)
end

function Exosphere.NeutralPopulation(
        scale::UnitScale{FT}, p::PP.Particle, profile::AbstractNeutralProfile; kw...,
    ) where {FT}
    iszero(p.q) || throw(
        ArgumentError("NeutralPopulation(scale, p::PlasmaPopulations.Particle, ...) requires q == 0 (got q = $(p.q))")
    )
    return NeutralPopulation(profile; mass = FT(p.m / scale.m0), kw...)
end

# ------------------------------------------------------------------------------
# Exosphere.AbstractNeutralModel -> PlasmaPopulations.Oriented VDF (SI m/s)
# ------------------------------------------------------------------------------

function Exosphere.local_vdf(
        model::AbstractNeutralModel,
        loc;
        t = nothing,
        species::Integer = 1,
        scale::Union{Nothing, UnitScale} = nothing,
    )
    kb = _model_kb(model)
    if scale === nothing && !isapprox(Float64(kb), KB_SI; rtol = 1.0e-5)
        throw(
            ArgumentError(
                "local_vdf: normalized model (kB = $kb) requires `scale::UnitScale` to construct a physical PlasmaPopulations VDF",
            )
        )
    end
    ns = neutral_state(model, loc; t = t, species = species)
    m = species_mass(model, species)
    v_scale = scale === nothing ? one(float(eltype(ns.u))) : scale.v0
    u_si = SVector{3}(ns.u[1] * v_scale, ns.u[2] * v_scale, ns.u[3] * v_scale)
    axis = SVector(zero(eltype(u_si)), zero(eltype(u_si)), one(eltype(u_si)))
    if ns.T <= zero(ns.T)
        return PP.Oriented(PP.Cold(), axis; u = u_si)
    end
    vth_si = sqrt((2 * kb * ns.T) / m) * v_scale
    return PP.Oriented(PP.BiMaxwellian(; vth = vth_si), axis; u = u_si)
end

# ------------------------------------------------------------------------------
# PlasmaPopulations.Population -> Exosphere.PlasmaState
# ------------------------------------------------------------------------------

function Exosphere.PlasmaState(pop::PP.Population)
    u_raw = PP.mean(pop.vdf)
    u = SVector{3}(u_raw[1], u_raw[2], u_raw[3])
    t_perp_eV, t_para_eV = PP.temperature_perp_para(pop)
    T_K = ((2 * t_perp_eV + t_para_eV) / 3) * (E_SI / KB_SI)
    return PlasmaState(pop.n, u, T_K, pop.particle.m)
end

function Exosphere.PlasmaState(scale::UnitScale{FT}, pop::PP.Population) where {FT}
    u_raw = PP.mean(pop.vdf)
    u = SVector{3, FT}(FT(u_raw[1]) / scale.v0, FT(u_raw[2]) / scale.v0, FT(u_raw[3]) / scale.v0)
    t_perp_eV, t_para_eV = PP.temperature_perp_para(pop)
    kBT_J = ((2 * t_perp_eV + t_para_eV) / 3) * E_SI
    return PlasmaState(
        FT(pop.n) / scale.n0,
        u,
        FT(kBT_J) / scale.T0,
        FT(pop.particle.m) / scale.m0,
    )
end

end # module ExospherePlasmaPopulationsExt
