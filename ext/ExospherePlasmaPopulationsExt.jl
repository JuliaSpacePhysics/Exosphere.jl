module ExospherePlasmaPopulationsExt

import Exosphere
using Exosphere: AbstractNeutralProfile, E_SI, KB_SI, NeutralPopulation, PlasmaState,
    UnitScale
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
