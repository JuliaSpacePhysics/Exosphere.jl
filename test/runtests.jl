using Adapt: Adapt
using Aqua: Aqua
using ExplicitImports: check_no_implicit_imports, check_no_stale_explicit_imports
using Exosphere
using Exosphere: AbstractAttenuation, AbstractInteractionChannel, AbstractNeutralGrid,
    AbstractNeutralModel, AbstractNeutralProfile, AbstractTemperatureModel,
    AbstractVelocityModel, CartesianNeutralGrid, ConstantTemperature, ConstantVelocity,
    CoupledExchange, GriddedNeutralField, HaserProfile, KineticChamberlainProfile, LindsayStebbingsCX, MomentSource,
    NeutralParticle, NeutralParticleBuffer, NeutralSourceBuffer, NeutralState,
    NoAttenuation, NonResonantExchange, SchunkNagyMomentumTransfer, SphericalNeutralGrid,
    TimeDependentProfile, VoronovIonization, ZeroVelocity, active_particles, cell_center,
    cell_volume, chamberlain_partition, chapman_function, charge_exchange_collision,
    charge_exchange_rate, collision_probability, compute_nonresonant_exchange,
    deposit_neutral_particle!, deposit_neutral_source!, effective_relative_speed,
    from_code_units, in_shadow, integrate_exosphere_box!, jeans_escape_flux,
    lindsay_stebbings_cx, local_scale_height, merge_sources!, n_components,
    neutral_particles, neutral_sources, neutral_temperature, neutral_velocity,
    particle_charge_exchange_rate, photoionization_creation_weight, photoionization_rate,
    reset_sources!, sample_to_grid!, schunk_nagy_momentum_transfer, shadow_factor,
    species_mass, sputtering_flux, strip_units, to_code_units, voronov_ionization
using ForwardDiff: ForwardDiff
using LinearAlgebra: dot, norm
import PlasmaPopulations as PP
using Random: MersenneTwister
using StaticArrays: SMatrix, SVector
using Statistics: cov, mean
using Test
using Unitful: @u_str, uconvert, ustrip

function _alloc_neutral_density(p, r)
    neutral_density(p, r)
    return @allocated neutral_density(p, r)
end

function _alloc_exosphere_profile(ep, x, y, z)
    ep(x, y, z)
    return @allocated ep(x, y, z)
end

function _alloc_shadow_factor(sc, x)
    shadow_factor(sc, x)
    return @allocated shadow_factor(sc, x)
end

function _alloc_exo_component_density(exo, r, c)
    neutral_density(exo, r; species = c)
    return @allocated neutral_density(exo, r; species = c)
end

function _alloc_exo_density(exo, r)
    neutral_density(exo, r)
    return @allocated neutral_density(exo, r)
end

function _alloc_exo_scale_height(exo, r, c)
    local_scale_height(exo, r; species = c)
    return @allocated local_scale_height(exo, r; species = c)
end

function _alloc_chapman(xp, cos_sza)
    chapman_function(xp, cos_sza)
    return @allocated chapman_function(xp, cos_sza)
end

function _alloc_photo_attenuation(exo, x, r)
    photo_attenuation(exo, x, r)
    return @allocated photo_attenuation(exo, x, r)
end

function _alloc_photo_attenuation_2arg(model, x)
    photo_attenuation(model, x)
    return @allocated photo_attenuation(model, x)
end

function _alloc_integrate_box!(sumN, sumNA, exo, c, h, depth, rcut)
    integrate_exosphere_box!(sumN, sumNA, exo, c, h, depth, rcut)
    return @allocated integrate_exosphere_box!(sumN, sumNA, exo, c, h, depth, rcut)
end

function _alloc_photoionization_rate(nu, n, att)
    photoionization_rate(nu, n, att)
    return @allocated photoionization_rate(nu, n, att)
end

function _alloc_charge_exchange_rate(sig, ni, nn, v)
    charge_exchange_rate(sig, ni, nn, v)
    return @allocated charge_exchange_rate(sig, ni, nn, v)
end

function _alloc_neutral_state(model, x, s)
    neutral_state(model, x; species = s)
    return @allocated neutral_state(model, x; species = s)
end

function _alloc_compute_exchange(ch, plasma, neutral, m_n, att)
    compute_exchange(ch, plasma, neutral, m_n; atten = att)
    return @allocated compute_exchange(ch, plasma, neutral, m_n; atten = att)
end

function _alloc_couple_point!(model, loc, ch, plasma, s)
    couple_point!(model, loc, ch, plasma; species = s)
    return @allocated couple_point!(model, loc, ch, plasma; species = s)
end

function _alloc_sample_velocity(rng, model, x, s)
    sample_velocity(rng, model, x; species = s)
    return @allocated sample_velocity(rng, model, x; species = s)
end

function _alloc_deposit_source!(model, loc, src, s)
    deposit_neutral_source!(model, loc, src, s)
    return @allocated deposit_neutral_source!(model, loc, src, s)
end

function _alloc_atomic_add!(arr, lin, val)
    Exosphere._atomic_add_linear!(arr, lin, val)
    return @allocated Exosphere._atomic_add_linear!(arr, lin, val)
end

struct _TestAtomicVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_TestAtomicVec) = size(v.data)
Base.getindex(v::_TestAtomicVec, i::Int) = v.data[i]
Base.setindex!(v::_TestAtomicVec, x, i::Int) = (v.data[i] = x)
Base.IndexStyle(::Type{<:_TestAtomicVec}) = IndexLinear()
Base.pointer(v::_TestAtomicVec) = pointer(v.data)
Base.pointer(v::_TestAtomicVec, i::Integer) = pointer(v.data, i)
Base.elsize(::Type{_TestAtomicVec{T}}) where {T} = sizeof(T)
Base.unsafe_convert(::Type{Ptr{T}}, v::_TestAtomicVec{T}) where {T} = pointer(v.data)

struct _TestFloat32Adaptor end
Adapt.adapt_storage(::_TestFloat32Adaptor, x::Array{Float64}) = Float32.(x)
Adapt.adapt_storage(::_TestFloat32Adaptor, x::Array{SVector{3, Float64}}) =
    SVector{3, Float32}.(x)

@testset "Exosphere.jl" begin
    @testset "Package Hygiene, Aqua.jl & API Docstrings" begin
        Aqua.test_all(
            Exosphere;
            ambiguities = true,
            piracies = true,
            stale_deps = true,
            deps_compat = (check_extras = (ignore = [:Test],),),
        )
        @test check_no_implicit_imports(Exosphere; skip = (Base, Core)) === nothing
        @test check_no_stale_explicit_imports(Exosphere) === nothing

        docs_meta = Base.Docs.meta(Exosphere)
        public_and_exported = if VERSION >= v"1.11.0-DEV.469"
            [
                s for s in names(Exosphere; all = true) if
                    s !== :Exosphere && Base.ispublic(Exosphere, s)
            ]
        else
            [s for s in names(Exosphere) if s !== :Exosphere]
        end
        missing_docstrings = [
            s for s in public_and_exported if
                !haskey(docs_meta, Base.Docs.Binding(Exosphere, s))
        ]
        @test isempty(missing_docstrings)
    end

    @testset "Validation & Edge Cases (v0.1.0 Backwards Compatibility)" begin
        # Profile constructor validation
        @test_throws ArgumentError ExponentialProfile(-1.0, 1.0, 0.5)
        @test_throws ArgumentError ExponentialProfile(Inf, 1.0, 0.5)
        @test_throws ArgumentError ExponentialProfile(1.0, 0.0, 0.5)
        @test_throws ArgumentError ExponentialProfile(1.0, 1.0, 0.0)

        @test_throws ArgumentError PowerLawProfile(-1.0, 1.0, 2.0)
        @test_throws ArgumentError PowerLawProfile(1.0, 0.0, 2.0)
        @test_throws ArgumentError PowerLawProfile(1.0, 1.0, -0.5)

        @test_throws ArgumentError ChamberlainProfile(-1.0, 1.0, 2.0)
        @test_throws ArgumentError ChamberlainProfile(1.0, 0.0, 2.0)
        @test_throws ArgumentError ChamberlainProfile(1.0, 1.0, Inf)

        @test_throws ArgumentError HaserProfile(; n0 = -1.0)
        @test_throws ArgumentError HaserProfile(; r0 = 0.0)
        @test_throws ArgumentError HaserProfile(; H = 0.0)
        @test_throws ArgumentError HaserProfile(; power = -1.0)
        @test_throws ArgumentError HaserProfile(; center = (NaN, 0.0, 0.0))

        # Clamping at r <= r0 and H = Inf exponential limit
        exp_inf = ExponentialProfile(5.0, 1.0, Inf)
        @test neutral_density(exp_inf, 0.5) == 5.0
        @test neutral_density(exp_inf, 3.0) == 5.0
        @test local_scale_height(exp_inf, 2.0) == 0.0

        pl = PowerLawProfile(7.0, 1.5, 2.0)
        @test neutral_density(pl, 0.8) == 7.0
        ch = ChamberlainProfile(7.0, 1.5, 2.0)
        @test neutral_density(ch, 0.8) == 7.0
        ep = HaserProfile(; n0 = 4.0, r0 = 1.5, H = 0.5, power = 2.0)
        @test ep(1.0) == 4.0
        @test local_scale_height(ep, 2.0) ≈ inv(2.0 / 2.0 + inv(0.5))

        # ShadowCylinder, OpticalDepth & ExosphereModel validation
        @test_throws ArgumentError ShadowCylinder(; solar_dir = (0.0, 0.0, 0.0))
        @test_throws ArgumentError ShadowCylinder(; solar_dir = [1.0, 0.0])

        @test_throws ArgumentError OpticalDepth(; cross_sections = [-0.1])
        @test_throws ArgumentError OpticalDepth(; cross_sections = [0.0, 0.0])
        @test_throws ArgumentError OpticalDepth(; cross_sections = [0.1], scale_heights = [1.0, 2.0])
        @test_throws ArgumentError OpticalDepth(; cross_sections = [0.1], solar_dir = (0.0, 0.0, 0.0))
        @test_throws ArgumentError OpticalDepth(; cross_sections = [0.1], cos_sza_floor = 0.0)
        @test_throws ArgumentError OpticalDepth(; cross_sections = [0.1], tau_floor = -1.0)
        @test_throws ArgumentError OpticalDepth(; cross_sections = [0.1], tau_cutoff = 0.0)
        @test_throws ArgumentError OpticalDepth(; cross_sections = [0.1], min_production = 1.5)

        p1 = NeutralPopulation(
            ExponentialProfile(100.0, 1.0, 0.2);
            mass = 16.0,
            temperature = ConstantTemperature(0.01),
        )
        p_zero_k = NeutralPopulation(
            PowerLawProfile(10.0, 1.0, 0.0);
            mass = 1.0,
            temperature = ConstantTemperature(0.01),
        )
        sc = ShadowCylinder(; solar_dir = (1.0, 0.0, 0.0), radius = 1.0)
        od = OpticalDepth(; cross_sections = [0.05], chapman = true)
        @test_throws ArgumentError ExosphereModel(
            p1; planet_radius = 1.0, shadow = sc, optical_depth = od,
        )
        @test_throws ArgumentError ExosphereModel(NeutralPopulation[]; planet_radius = 1.0)
        @test_throws ArgumentError ExosphereModel(
            p1, p_zero_k; planet_radius = 1.0, optical_depth = od,
        )
        od_zero_h = OpticalDepth(; cross_sections = [0.05])
        @test_throws ArgumentError ExosphereModel(
            p_zero_k; planet_radius = 1.0, optical_depth = od_zero_h,
        )

        # Unattenuated ExosphereModel & BoundsError
        exo_plain = ExosphereModel([p1]; planet_radius = 1.0)
        @test photo_attenuation(exo_plain, SVector(-2.0, 0.0, 0.0), 2.0) == 1.0
        @test exo_plain.attenuation isa NoAttenuation
        @test_throws BoundsError local_scale_height(exo_plain, 1.5; species = 0)
        @test_throws BoundsError local_scale_height(exo_plain, 1.5; species = 2)

        # Explicit scale_heights & chapman_component override
        od_custom = OpticalDepth(;
            cross_sections = [0.05, 0.01],
            scale_heights = [0.4, nothing],
            chapman = true,
            chapman_component = 2,
        )
        p2 = NeutralPopulation(
            PowerLawProfile(10.0, 1.0, 2.0);
            mass = 1.0,
            temperature = ConstantTemperature(0.01),
        )
        exo_custom = ExosphereModel(p1, p2; planet_radius = 1.0, optical_depth = od_custom)
        @test local_scale_height(exo_custom, 2.0; species = 1) ≈ 0.4
        @test local_scale_height(exo_custom, 2.0; species = 2) ≈ 1.0
        @test exo_custom.attenuation.chapman_component == 2

        # Non-Chapman grazing shadow, tau_cutoff, and chapman_tau_max branches
        od_cut = OpticalDepth(;
            cross_sections = [5.0],
            chapman = false,
            min_production = 1.0e-5,
            tau_cutoff = 2.0,
        )
        exo_cut = ExosphereModel(p1; planet_radius = 1.0, optical_depth = od_cut)
        @test photo_attenuation(exo_cut, SVector(-1.5, 0.5, 0.0), hypot(-1.5, 0.5)) == 1.0e-5
        @test photo_attenuation(exo_cut, SVector(1.0, 0.0, 0.0), 1.0) == 1.0e-5
        @test 1.0e-5 < photo_attenuation(exo_cut, SVector(-1.5, 2.3, 0.0), hypot(-1.5, 2.3)) < 1.0

        od_tmax = OpticalDepth(;
            cross_sections = [1.0],
            chapman = true,
            min_production = 1.0e-4,
            chapman_tau_max = 0.5,
        )
        exo_tmax = ExosphereModel(p1; planet_radius = 1.0, optical_depth = od_tmax)
        @test photo_attenuation(exo_tmax, SVector(1.0, 0.0, 0.0), 1.0) ≈ 1.0e-4

        # Chapman function branches (y < 8, 8 <= y < 100, y >= 100 for dayside & nightside)
        @test chapman_function(20.0, 0.7) > 1.0
        @test 0.0 < chapman_function(200.0, 1.0) < 2.0
        @test chapman_function(25000.0, 1.0) ≈ 1.0
        @test chapman_function(20.0, -0.1) > 1.0
        @test chapman_function(200.0, -0.9) > 0.0
        @test chapman_function(25000.0, -0.95) == 0.0

        # Box quadrature: fully interior, 2D collapsed axis, and analytic sinh(b)/b accuracy
        sumN = zeros(1)
        sumNA = zeros(1)
        @test integrate_exosphere_box!(
            sumN, sumNA, exo_plain, SVector(0.2, 0.0, 0.0), SVector(0.2, 0.2, 0.2), 0, 1.0,
        ) == 0.0
        @test iszero(sumN) && iszero(sumNA)

        fill!(sumN, 0.0)
        fill!(sumNA, 0.0)
        area_straddle = integrate_exosphere_box!(
            sumN, sumNA, exo_plain, SVector(1.0, 0.0, 0.0), SVector(0.4, 0.4, 0.0), 0, 1.0,
        )
        @test 0.0 < area_straddle < 0.16
        @test sumN[1] > 0.0

        p_wide = NeutralPopulation(
            ExponentialProfile(10.0, 1.0, 1.0);
            mass = 16.0,
            temperature = ConstantTemperature(0.01),
        )
        exo_wide = ExosphereModel(p_wide; planet_radius = 1.0)
        fill!(sumN, 0.0)
        fill!(sumNA, 0.0)
        dx, dy, dz = 0.2, 1.0e-5, 1.0e-5
        x0 = 2.0
        vol_exact = integrate_exosphere_box!(
            sumN, sumNA, exo_wide, SVector(x0, 0.0, 0.0), SVector(dx, dy, dz), 0, 1.0,
        )
        @test vol_exact ≈ dx * dy * dz
        b = 0.5 * dx / 1.0
        n_exact = 10.0 * exp(-(x0 - 1.0) / 1.0) * (sinh(b) / b) * dx * dy * dz
        @test isapprox(sumN[1], n_exact; rtol = 1.0e-9)
    end

    @testset "Neutral Profiles (1D/2D/3D & Allocation-Free)" begin
        exp_p = ExponentialProfile(10.0, 1.0, 0.5)
        @test neutral_density(exp_p, 1.0) ≈ 10.0
        @test neutral_density(exp_p, 1.5) ≈ 10.0 * exp(-1.0)
        @test local_scale_height(exp_p, 2.0) ≈ 0.5
        @test _alloc_neutral_density(exp_p, 1.5) == 0

        pl_p = PowerLawProfile(10.0, 1.0, 2.0)
        @test neutral_density(pl_p, 2.0) ≈ 2.5
        @test local_scale_height(pl_p, 2.0) ≈ 1.0
        @test _alloc_neutral_density(pl_p, 2.0) == 0

        ch_p = ChamberlainProfile(10.0, 1.0, 2.0)
        @test neutral_density(ch_p, 2.0) ≈ 10.0 * exp(-1.0)
        @test local_scale_height(ch_p, 2.0) ≈ 2.0
        @test _alloc_neutral_density(ch_p, 2.0) == 0

        ep = HaserProfile(; n0 = 4.0, r0 = 1.0, H = 0.5, center = (1.0, 0.0, 0.0), power = 0.0)
        @test ep(1.0) ≈ 4.0
        @test ep(2.5, 0.0) ≈ 4.0 * exp(-1.0)
        @test ep(1.0, 0.3, 0.4) ≈ 4.0
        @test _alloc_exosphere_profile(ep, 1.5, 0.2, -0.1) == 0

        haser = HaserProfile(; n0 = 9.0, r0 = 1.0, H = Inf, power = 2.0)
        @test haser(3.0, 0.0, 0.0) ≈ 1.0
    end

    @testset "ShadowCylinder, OpticalDepth, Chapman & Box Quadrature" begin
        sc = ShadowCylinder(; solar_dir = (1.0, 0.0, 0.0), radius = 1.0, half_height = 5.0)
        @test shadow_factor(sc, 2.0, 0.0, 0.0) == 1.0
        @test shadow_factor(sc, -2.0, 0.5, 0.0) == 0.0
        @test shadow_factor(sc, -2.0, 1.5, 0.0) == 1.0
        @test shadow_factor(sc, -6.0, 0.5, 0.0) == 1.0

        p1 = NeutralPopulation(
            ExponentialProfile(100.0, 1.0, 0.2);
            mass = 16.0,
            temperature = ConstantTemperature(0.01),
        )
        p2 = NeutralPopulation(
            PowerLawProfile(10.0, 1.0, 2.0);
            mass = 1.0,
            temperature = ConstantTemperature(0.01),
        )
        od = OpticalDepth(; cross_sections = (0.05, 0.0), solar_dir = (1.0, 0.0, 0.0), chapman = true)
        exo = ExosphereModel(p1, p2; planet_radius = 1.0, optical_depth = od, inner_radius = 1.0)
        @test n_components(exo) == 2
        @test neutral_density(exo, 0.9; species = 1) == 0.0
        @test neutral_density(exo, 1.0) ≈ 110.0

        @test chapman_function(20.0, 1.0) ≈ 1.0 atol = 0.05
        att_day = photo_attenuation(exo, SVector(1.5, 0.0, 0.0), 1.5)
        att_night = photo_attenuation(exo, SVector(-1.5, 0.0, 0.0), 1.5)
        @test 0.0 < att_night < att_day <= 1.0

        sumN = zeros(2)
        sumNA = zeros(2)
        vol = integrate_exosphere_box!(sumN, sumNA, exo, SVector(1.5, 0.0, 0.0), SVector(0.2, 0.2, 0.2), 0, 1.0)
        @test vol ≈ 0.008
        @test sumN[1] > 0.0 && sumNA[1] > 0.0 && sumNA[1] <= sumN[1]

        @test photoionization_rate(2.0, 3.0, 0.5) ≈ 3.0
        @test charge_exchange_rate(0.1, 2.0, 3.0, 4.0) ≈ 2.4
    end

    @testset "NeutralPopulation & Native Velocity Sampling" begin
        @test_throws ArgumentError NeutralPopulation(ExponentialProfile(10.0, 1.0, 0.5); mass = -1.0)
        @test_throws ArgumentError NeutralPopulation(ExponentialProfile(10.0, 1.0, 0.5); mass = 0.0)

        # Default temperature is cold (0.0) matching mass precision; plain velocity/temperature accepted
        pop_cold = NeutralPopulation(
            ExponentialProfile(10.0, 1.0, 0.5);
            mass = 16.0,
            velocity = (1.0, -2.0, 0.5),
        )
        @test isbits(pop_cold)
        @test species_mass(pop_cold) == 16.0
        st_cold = neutral_state(pop_cold, SVector(1.5, 0.0, 0.0))
        @test st_cold.T == 0.0
        @test st_cold.u == SVector(1.0, -2.0, 0.5)

        rng = MersenneTwister(42)
        exo_cold = ExosphereModel(pop_cold; planet_radius = 1.0, kB = 1.0)
        @test sample_velocity(rng, exo_cold, SVector(1.5, 0.0, 0.0)) == SVector(1.0, -2.0, 0.5)
        @test _alloc_sample_velocity(rng, exo_cold, SVector(1.5, 0.0, 0.0), 1) == 0

        # Thermal Maxwellian sampling (code units, kB = 1)
        pop_warm = NeutralPopulation(
            ExponentialProfile(10.0, 1.0, 0.5);
            mass = 16.0,
            velocity = (1.0, 0.5, -0.25),
            temperature = 0.08,
        )
        exo_warm = ExosphereModel(pop_warm; planet_radius = 1.0, kB = 1.0)
        @test _alloc_sample_velocity(rng, exo_warm, SVector(1.5, 0.0, 0.0), 1) == 0
        samples = [sample_velocity(rng, exo_warm, SVector(1.5, 0.0, 0.0)) for _ in 1:40_000]
        @test isapprox(mean(samples), SVector(1.0, 0.5, -0.25); atol = 5.0e-3)
        expected_var = 0.08 / 16.0
        v_est = mean(s -> sum(abs2, s - SVector(1.0, 0.5, -0.25)), samples)
        @test isapprox(v_est, 3 * expected_var; rtol = 0.03)

        # Physical SI sampling on mars_exosphere() (200 K cold O -> σ ≈ 322 m/s)
        mars = mars_exosphere()
        @test n_components(mars) == 3
        x_m = SVector(3.39e6 + 4.0e5, 0.0, 0.0)
        si_samples = [sample_velocity(rng, mars, x_m; species = 1) for _ in 1:20_000]
        sigma_o = sqrt(Exosphere.KB_SI * 200.0 / species_mass(mars, 1))
        @test isapprox(sigma_o, 322.4; rtol = 0.01)
        v2_si = mean(s -> sum(abs2, s), si_samples)
        @test isapprox(v2_si, 3 * sigma_o^2; rtol = 0.04)

        # Float32 precision preservation
        st32 = NeutralState(10.0f0, SVector(1.0f0, 0.0f0, 0.0f0), 200.0f0)
        @test (@inferred sample_velocity(rng, st32, Float32(16 * Exosphere.U_SI))) isa SVector{3, Float32}
    end

    @testset "3D Asymmetric, Composite, Tabulated, Temporal Profiles & Kinematics" begin
        # DayNightProfile
        base_exp = ExponentialProfile(100.0, 1.0, 0.2)
        dn = DayNightProfile(base_exp; solar_dir = (1.0, 0.0, 0.0), asymmetry = 0.5, min_factor = 0.2)
        @test isbits(dn)
        @test neutral_density(dn, SVector(1.5, 0.0, 0.0)) ≈ 1.5 * neutral_density(base_exp, 1.5)
        @test neutral_density(dn, SVector(-1.5, 0.0, 0.0)) ≈ 0.5 * neutral_density(base_exp, 1.5)
        @test neutral_density(dn, SVector(0.0, 1.5, 0.0)) ≈ neutral_density(base_exp, 1.5)
        @test local_scale_height(dn, SVector(1.5, 0.0, 0.0)) ≈ 0.2

        # PlumeProfile
        plume = PlumeProfile(;
            n0 = 50.0, origin = (0.0, 0.0, -1.0), axis = (0.0, 0.0, -1.0),
            r0 = 0.1, H = 0.5, k = 2.0, opening_angle = 0.3,
        )
        @test isbits(plume)
        @test neutral_density(plume, SVector(0.0, 0.0, -1.2)) > neutral_density(plume, SVector(0.1, 0.0, -1.2))
        @test neutral_density(plume, SVector(0.0, 0.0, 1.2)) == 0.0

        # CompositeProfile (cold + hot corona)
        comp = CompositeProfile(ExponentialProfile(100.0, 1.0, 0.1), ExponentialProfile(5.0, 1.0, 1.0))
        @test isbits(comp)
        @test neutral_density(comp, 1.2) ≈ 100.0 * exp(-2.0) + 5.0 * exp(-0.2)
        n1 = 100.0 * exp(-2.0)
        n2 = 5.0 * exp(-0.2)
        @test local_scale_height(comp, 1.2) ≈ (n1 + n2) / (n1 / 0.1 + n2 / 1.0)

        # TabulatedRadialProfile (SVector isbits GPU-ready)
        rs_s = SVector(1.0, 1.5, 2.0, 3.0)
        ns_s = SVector(100.0, 100.0 * exp(-1.0), 100.0 * exp(-2.0), 100.0 * exp(-4.0))
        tab = TabulatedRadialProfile(rs_s, ns_s; log_interp = true)
        @test isbits(tab)
        @test neutral_density(tab, 1.25) ≈ 100.0 * exp(-0.5)
        @test local_scale_height(tab, 1.25) ≈ 0.5
        @test neutral_density(tab, 4.0) == 0.0

        # TimeDependentProfile
        td = TimeDependentProfile((x, t) -> (t === nothing ? 1.0 : 1.0 + t) * exp(-norm(x)))
        @test neutral_density(td, SVector(1.0, 0.0, 0.0); t = 2.0) ≈ 3.0 * exp(-1.0)

        # Velocity & Temperature models
        @test neutral_velocity(ZeroVelocity(), SVector(1.0, 2.0, 3.0)) == SVector(0.0, 0.0, 0.0)
        corot = CorotationVelocity((0.0, 0.0, 2.0))
        @test neutral_velocity(corot, SVector(1.0, 0.0, 0.0)) == SVector(0.0, 2.0, 0.0)
        outf = RadialOutflowVelocity(3.0)
        @test neutral_velocity(outf, SVector(0.0, 2.0, 0.0)) ≈ SVector(0.0, 3.0, 0.0)
        @test neutral_velocity(outf, SVector(0.0, 0.0, 0.0)) == SVector(0.0, 0.0, 0.0)
        dnt = DayNightTemperature(; T_day = 0.05, T_night = 0.01)
        @test neutral_temperature(dnt, SVector(2.0, 0.0, 0.0)) ≈ 0.05
        @test neutral_temperature(dnt, SVector(-2.0, 0.0, 0.0)) ≈ 0.01
        @test neutral_temperature(dnt, SVector(0.0, 2.0, 0.0)) ≈ 0.03
    end

    @testset "GPU/isbits Tuple ExosphereModel & RayOpticalDepth" begin
        pop_o = NeutralPopulation(
            ExponentialProfile(100.0, 1.0, 0.2);
            mass = 16.0,
            velocity = CorotationVelocity((0.0, 0.0, 0.01)),
            temperature = ConstantTemperature(0.01),
        )
        pop_h = NeutralPopulation(
            PowerLawProfile(10.0, 1.0, 2.0);
            mass = 1.0,
            temperature = ConstantTemperature(0.02),
        )
        od_s = OpticalDepth(; cross_sections = (0.05, 0.01), chapman = true)
        exo_s = ExosphereModel(pop_o, pop_h; planet_radius = 1.0, optical_depth = od_s, kB = 1.0)
        @test isbits(exo_s)
        @test n_components(exo_s) == 2
        @test species_mass(exo_s, 1) == 16.0
        @test species_mass(exo_s, 2) == 1.0

        # Exact parity between tuple-backed and vector-backed ExosphereModel
        od_v = OpticalDepth(; cross_sections = [0.05, 0.01], chapman = true)
        exo_v = ExosphereModel(NeutralPopulation[pop_o, pop_h]; planet_radius = 1.0, optical_depth = od_v)
        x_q = SVector(1.4, 0.3, 0.0)
        r_q = norm(x_q)
        @test neutral_density(exo_s, r_q) ≈ neutral_density(exo_v, r_q)
        @test neutral_density(exo_s, r_q; species = 1) ≈ neutral_density(exo_v, r_q; species = 1)
        @test neutral_density(exo_s, r_q; species = 2) ≈ neutral_density(exo_v, r_q; species = 2)
        @test photo_attenuation(exo_s, x_q, r_q) ≈ photo_attenuation(exo_v, x_q, r_q)

        # Float32 tuple ExosphereModel isbits & inferred
        pop_o32 = NeutralPopulation(
            ExponentialProfile(100.0f0, 1.0f0, 0.2f0; FT = Float32);
            mass = 16.0f0,
            temperature = ConstantTemperature(0.01f0),
        )
        od32 = OpticalDepth(; cross_sections = (0.05f0,), chapman = true, FT = Float32)
        exo32 = ExosphereModel(pop_o32; planet_radius = 1.0f0, optical_depth = od32, FT = Float32)
        @test isbits(exo32)
        @test (@inferred neutral_density(exo32, 1.5f0)) isa Float32
        @test (@inferred photo_attenuation(exo32, SVector(1.5f0, 0.0f0, 0.0f0), 1.5f0)) isa Float32
        sumN32 = zeros(Float32, 1)
        sumNA32 = zeros(Float32, 1)
        @test (
            @inferred integrate_exosphere_box!(
                sumN32, sumNA32, exo32, SVector(1.5f0, 0.0f0, 0.0f0),
                SVector(0.2f0, 0.2f0, 0.2f0), 0, 1.0f0,
            )
        ) isa Float32

        # RayOpticalDepth vs analytic vertical optical depth at subsolar point
        rod = RayOpticalDepth(;
            cross_sections = (0.05, 0.0), solar_dir = (1.0, 0.0, 0.0), s_max = 6.0,
            planet_radius = 1.0, n_quad = 16,
        )
        exo_ray = ExosphereModel(pop_o, pop_h; planet_radius = 1.0, attenuation = rod)
        @test isbits(exo_ray)
        # Analytic integral along +x from x = 1.4 to ∞ of 100 * exp(-(x - 1)/0.2) * 0.05 dx = 100 * exp(-2) * 0.05 * 0.2
        tau_exact = 100.0 * exp(-(1.4 - 1.0) / 0.2) * 0.05 * 0.2
        att_ray_day = photo_attenuation(exo_ray, SVector(1.4, 0.0, 0.0))
        @test isapprox(att_ray_day, exp(-tau_exact); rtol = 1.0e-4)
        # Solid-body nightside shadow
        @test photo_attenuation(exo_ray, SVector(-1.5, 0.5, 0.0)) == rod.min_production
        @test _alloc_photo_attenuation_2arg(exo_ray, SVector(1.4, 0.0, 0.0)) == 0
    end

    @testset "Conservative Charge-Neutral Interactions & Kinetic Kernels" begin
        plasma = PlasmaState(5.0, SVector(-2.0, 0.5, -0.3), 0.15, 16.0)
        neutral = NeutralState(100.0, SVector(0.1, 0.4, 0.0), 0.01)
        m_n = 16.0

        # 1. Photoionization conservation (code units, kB = 1)
        ch_ph = Photoionization(1.0e-5; E_excess = 0.05)
        ex_ph = compute_exchange(ch_ph, plasma, neutral, m_n; atten = 0.8, kB = 1)
        R_ph = photoionization_rate(1.0e-5, neutral.n, 0.8)
        @test ex_ph.plasma.dn ≈ R_ph
        @test ex_ph.plasma.dn + ex_ph.neutral.dn == 0.0
        @test norm(ex_ph.plasma.dmom + ex_ph.neutral.dmom) <= 1.0e-15
        @test isapprox(ex_ph.plasma.dE + ex_ph.neutral.dE, R_ph * 0.05; rtol = 1.0e-14)

        # 2. Electron-impact ionization conservation (callable rate)
        ch_imp = ElectronImpactIonization(Te -> 2.0e-4 * sqrt(Te); E_ion = 0.1)
        ex_imp = compute_exchange(ch_imp, plasma, neutral, m_n; n_e = 6.0, T_e = 0.25, kB = 1)
        R_imp = (2.0e-4 * 0.5) * 6.0 * neutral.n
        @test ex_imp.plasma.dn ≈ R_imp
        @test ex_imp.plasma.dn + ex_imp.neutral.dn == 0.0
        @test norm(ex_imp.plasma.dmom + ex_imp.neutral.dmom) <= 1.0e-15
        @test isapprox(ex_imp.plasma.dE + ex_imp.neutral.dE, -R_imp * 0.1; rtol = 1.0e-14)

        # 3. Resonant charge exchange exact conservation
        ch_cx = ResonantChargeExchange(v -> 1.0e-3 * (1.0 + 0.01 * v))
        ex_cx = compute_exchange(ch_cx, plasma, neutral, m_n; kB = 1)
        @test ex_cx.plasma.dn == 0.0 && ex_cx.neutral.dn == 0.0
        @test ex_cx.plasma.dmom == -ex_cx.neutral.dmom
        @test ex_cx.plasma.dE == -ex_cx.neutral.dE

        # 4. Non-resonant charge exchange 4-species conservation (H+ + O -> H + O+)
        ion_h = PlasmaState(4.0, SVector(-3.0, 0.2, 0.0), 0.2, 1.0)
        ch_nrcx = NonResonantChargeExchange(2.0e-3; E_defect = 0.02)
        nr = compute_nonresonant_exchange(ch_nrcx, ion_h, neutral, 16.0; kB = 1)
        @test nr.ion_loss.dn + nr.ion_gain.dn == 0.0
        @test nr.neutral_loss.dn + nr.neutral_gain.dn == 0.0
        @test nr.ion_loss.dn + nr.neutral_gain.dn == 0.0
        @test norm(nr.ion_loss.dmom + nr.ion_gain.dmom + nr.neutral_loss.dmom + nr.neutral_gain.dmom) <= 1.0e-12
        R_nr = -nr.ion_loss.dn
        @test isapprox(
            nr.ion_loss.dE + nr.ion_gain.dE + nr.neutral_loss.dE + nr.neutral_gain.dE,
            R_nr * 0.02;
            rtol = 1.0e-12,
        )

        # 5. Elastic collision exact conservation & equal-mass resonant CX limit
        ch_el_neq = ElasticCollision(2.0e-3; is_cross_section = true)
        ex_el_neq = compute_exchange(ch_el_neq, ion_h, neutral, 16.0; kB = 1)
        @test ex_el_neq.plasma.dn == 0.0 && ex_el_neq.neutral.dn == 0.0
        @test ex_el_neq.plasma.dmom == -ex_el_neq.neutral.dmom
        @test ex_el_neq.plasma.dE == -ex_el_neq.neutral.dE
        # Equal-mass σ_mt = 2 * σ_cx reduces identically to resonant CX!
        ex_cx_const = compute_exchange(ResonantChargeExchange(1.0e-3), plasma, neutral, 16.0; kB = 1)
        ex_el_eq = compute_exchange(ElasticCollision(2.0e-3; is_cross_section = true), plasma, neutral, 16.0; kB = 1)
        @test isapprox(ex_el_eq.plasma.dmom, ex_cx_const.plasma.dmom; rtol = 1.0e-14)
        @test isapprox(ex_el_eq.plasma.dE, ex_cx_const.plasma.dE; rtol = 1.0e-14)

        # Collision frequency mode (Maxwell molecule)
        ch_el_nu = ElasticCollision(1.0e-4; is_cross_section = false)
        ex_el_nu = compute_exchange(ch_el_nu, ion_h, neutral, 16.0; kB = 1)
        @test ex_el_nu.plasma.dmom == -ex_el_nu.neutral.dmom
        @test ex_el_nu.plasma.dE == -ex_el_nu.neutral.dE

        # 6. Recombination conservation
        ch_rec = Recombination(1.0e-5; E_rad = 0.03)
        ex_rec = compute_exchange(ch_rec, plasma, neutral, m_n; n_e = 5.0, T_e = 0.1, kB = 1)
        R_rec = 1.0e-5 * 5.0 * 5.0
        @test ex_rec.plasma.dn ≈ -R_rec
        @test ex_rec.plasma.dn + ex_rec.neutral.dn == 0.0
        @test norm(ex_rec.plasma.dmom + ex_rec.neutral.dmom) <= 1.0e-15
        @test isapprox(ex_rec.plasma.dE + ex_rec.neutral.dE, -R_rec * 0.03; rtol = 1.0e-12)

        # Combined tuple of channels
        channels = (ch_ph, ch_cx, ch_el_nu, ch_rec)
        ex_all = compute_exchange(channels, plasma, neutral, m_n; atten = 0.8, n_e = 5.0, T_e = 0.1, kB = 1)
        @test ex_all.plasma.dn ≈ ex_ph.plasma.dn + ex_rec.plasma.dn
        @test _alloc_compute_exchange(channels, plasma, neutral, m_n, 0.8) == 0

        # Float32 default kB does not widen to Float64
        p32 = PlasmaState(5.0f6, SVector(-2.0f5, 0.0f0, 0.0f0), 1.0f5, Float32(16 * Exosphere.U_SI))
        n32 = NeutralState(1.0f12, SVector(0.0f0, 0.0f0, 0.0f0), 200.0f0)
        @test (@inferred effective_relative_speed(p32, n32, Float32(16 * Exosphere.U_SI))) isa Float32
        @test (@inferred compute_exchange(ResonantChargeExchange(2.0f-19), p32, n32, Float32(16 * Exosphere.U_SI))).plasma.dE isa Float32

        # Kinetic / Hybrid-PIC kernels
        @test collision_probability(0.0, 0.1) == 0.0
        @test collision_probability(1.0e-12, 1.0) ≈ 1.0e-12
        @test collision_probability(2.0, 0.5) ≈ 1.0 - exp(-1.0)
        @test particle_charge_exchange_rate(1.0e-3, 100.0, 5.0) ≈ 0.5
        @test photoionization_creation_weight(1.0e-5, 100.0, 0.8, 0.01, 2.0) ≈ 1.6e-5
        @test sputtering_flux(1.0e10, 0.05) ≈ 5.0e8

        v_i = SVector(-4.0, 1.0, 0.0)
        v_n = SVector(0.1, -0.2, 0.3)
        ev = charge_exchange_collision(SVector(1.5, 0.0, 0.0), v_i, 16.0, 2.5, v_n, 1)
        @test ev.ion_vel == v_n
        @test ev.ena.vel == v_i
        @test ev.ena.mass == 16.0 && ev.ena.weight == 2.5 && ev.ena.species == Int32(1)
        @test ev.neutral_delta.dmom ≈ 16.0 * 2.5 * (v_i - v_n)
        @test ev.neutral_delta.dE ≈ 0.5 * 16.0 * 2.5 * (dot(v_i, v_i) - dot(v_n, v_n))
    end

    @testset "GriddedNeutralField, Two-Way Coupling, CIC Conservation & Adapt" begin
        pop_o = NeutralPopulation(
            ExponentialProfile(100.0, 1.0, 0.5);
            mass = 16.0,
            velocity = CorotationVelocity((0.0, 0.0, 0.05)),
            temperature = ConstantTemperature(0.02),
        )
        exo = ExosphereModel(
            pop_o;
            planet_radius = 1.0,
            shadow = ShadowCylinder(; solar_dir = (1.0, 0.0, 0.0), radius = 1.0),
            kB = 1.0,
        )

        # 3D Cartesian GriddedNeutralField (one-way tabulated vs two-way)
        grid3 = CartesianNeutralGrid((-2.0, -2.0, -2.0), (0.5, 0.5, 0.5), (9, 9, 9))
        @test isbits(grid3)
        @test cell_volume(grid3) ≈ 0.125
        @test cell_center(grid3, CartesianIndex(1, 1, 1)) == SVector(-2.0, -2.0, -2.0)

        field_1way = GriddedNeutralField(grid3, 1; masses = (16.0,), two_way = false, background = exo, kB = 1.0)
        @test neutral_sources(field_1way) === nothing
        @test neutral_particles(field_1way) === nothing
        sample_to_grid!(field_1way, exo)

        # Particle-only feedback (no moment source buffer) works independently
        field_ponly = GriddedNeutralField(grid3, 1; masses = (16.0,), two_way = false, particle_capacity = 8, kB = 1.0)
        @test neutral_sources(field_ponly) === nothing
        @test neutral_particles(field_ponly) !== nothing
        deposit_neutral_source!(field_ponly, SVector(1.0, 0.0, 0.0), MomentSource(1.0, (0.0, 0.0, 0.0), 0.0), 1)
        deposit_neutral_particle!(field_ponly, NeutralParticle((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), 16.0, 1.0, 1))
        @test length(active_particles(neutral_particles(field_ponly))) == 1
        reset_sources!(field_ponly)
        @test isempty(active_particles(neutral_particles(field_ponly)))
        # Mismatched kB or mass rejected by sample_to_grid!
        field_bad_kb = GriddedNeutralField(grid3, 1; masses = (16.0,))
        @test_throws ArgumentError sample_to_grid!(field_bad_kb, exo)
        field_bad_m = GriddedNeutralField(grid3, 1; masses = (1.0,), kB = 1.0)
        @test_throws ArgumentError sample_to_grid!(field_bad_m, exo)
        # Exact match at grid nodes and fallback outside grid
        x_node = cell_center(grid3, CartesianIndex(8, 5, 5))
        @test neutral_state(field_1way, x_node; species = 1).n ≈ neutral_state(exo, x_node; species = 1).n
        @test neutral_state(field_1way, SVector(5.0, 0.0, 0.0); species = 1).n ≈
            neutral_state(exo, SVector(5.0, 0.0, 0.0); species = 1).n

        # Two-way field with Eulerian source buffer + kinetic particle buffer + RayOpticalDepth
        rod = RayOpticalDepth(; cross_sections = (0.01,), s_max = 4.0, planet_radius = 1.0, n_quad = 8)
        field_2way = GriddedNeutralField(
            grid3, exo;
            two_way = true,
            particle_capacity = 16,
            attenuation = rod,
        )
        @test neutral_sources(field_2way) !== nothing
        @test neutral_particles(field_2way) !== nothing
        sample_to_grid!(field_2way, exo)

        # Couple at arbitrary off-grid point & verify exact CIC conservation
        x_pt = SVector(1.37, -0.22, 0.19)
        ion = PlasmaState(5.0, SVector(-2.0, 0.3, 0.0), 0.1, 16.0)
        channels = (Photoionization(1.0e-5), ResonantChargeExchange(2.0e-3))
        reset_sources!(field_2way)
        psrc = couple_point!(field_2way, x_pt, channels, ion; species = 1)
        sbuf = neutral_sources(field_2way)
        @test sum(sbuf.dn) ≈ -psrc.dn
        @test isapprox(sum(sbuf.dmom), -psrc.dmom; rtol = 1.0e-13)
        @test isapprox(sum(sbuf.dE), -psrc.dE; rtol = 1.0e-13)
        @test _alloc_couple_point!(field_2way, x_pt, channels, ion, 1) == 0

        # Matched-grid direct cell coupling via CartesianIndex
        reset_sources!(field_2way)
        idx = CartesianIndex(8, 5, 5)
        psrc_idx = couple_point!(field_2way, idx, channels, ion; species = 1)
        @test sbuf.dn[idx, 1] ≈ -psrc_idx.dn
        @test sbuf.dmom[idx, 1] ≈ -psrc_idx.dmom
        @test sbuf.dE[idx, 1] ≈ -psrc_idx.dE

        # Multi-threaded buffer reduction helper
        buf_b = NeutralSourceBuffer(Float64, (9, 9, 9), 1)
        merge_sources!(buf_b, sbuf)
        @test buf_b.dn[idx, 1] == sbuf.dn[idx, 1]

        # Kinetic ENA particle buffer (zero-alloc push below capacity)
        ena = NeutralParticle(x_pt, SVector(-3.0, 0.0, 0.0), 16.0, 1.0, Int32(1))
        deposit_neutral_particle!(field_2way, ena)
        @test length(active_particles(neutral_particles(field_2way))) == 1
        @test active_particles(neutral_particles(field_2way))[1] == ena
        # Static one-way model ignores particle & source deposition at zero cost
        @test deposit_neutral_particle!(exo, ena) === nothing
        @test _alloc_deposit_source!(exo, x_pt, psrc, 1) == 0
        reset_sources!(field_2way)
        @test isempty(active_particles(neutral_particles(field_2way)))

        # SphericalNeutralGrid (1D radial & 2D axisymmetric & 3D)
        r_nodes = collect(range(1.0, 3.0; length = 11))
        sgrid_2d = SphericalNeutralGrid(r_nodes; ntheta = 8, nphi = 1)
        sfield_2d = GriddedNeutralField(sgrid_2d, 1; masses = (16.0,), two_way = true, kB = 1.0)
        sample_to_grid!(sfield_2d, exo)
        x_sp = SVector(1.4, 0.6, 0.0)
        @test neutral_density(sfield_2d, x_sp; species = 1) > 0.0
        psrc_sp = couple_point!(sfield_2d, x_sp, (ResonantChargeExchange(1.0e-3),), ion; species = 1)
        @test isapprox(sum(sfield_2d.sources.dmom), -psrc_sp.dmom; rtol = 1.0e-13)

        # Adaptive box quadrature on general AbstractNeutralModel (GriddedNeutralField)
        sumN_g = zeros(1)
        sumNA_g = zeros(1)
        vol_g = integrate_exosphere_box!(
            sumN_g, sumNA_g, field_2way, SVector(1.5, 0.0, 0.0), SVector(0.2, 0.2, 0.2), 0, 1.0,
        )
        @test vol_g ≈ 0.008 && sumN_g[1] > 0.0 && sumNA_g[1] > 0.0

        # Adapt.jl extension (GPU-style array backend & Float32 element adaptation)
        f32_adapted = Adapt.adapt(_TestFloat32Adaptor(), field_2way)
        @test eltype(f32_adapted.n) === Float32
        @test eltype(f32_adapted.u) === SVector{3, Float32}
        @test eltype(f32_adapted.sources.dn) === Float32
        @test Adapt.adapt(Array, field_1way).n == field_1way.n
    end

    @testset "Automatic Differentiation (ForwardDiff)" begin
        exp_p = ExponentialProfile(100.0, 1.0, 0.25)
        pl_p = PowerLawProfile(10.0, 1.0, 2.0)
        ch_p = ChamberlainProfile(50.0, 1.0, 2.0)
        ep = HaserProfile(; n0 = 10.0, r0 = 1.0, H = 0.5, power = 1.0)
        plume = PlumeProfile(;
            n0 = 20.0, origin = (0.0, 0.0, -1.0), axis = (0.0, 0.0, -1.0),
            r0 = 0.1, H = 0.5, k = 2.0, opening_angle = 0.4,
        )

        # Analytic radial derivative checks
        r0 = 1.6
        @test ForwardDiff.derivative(r -> neutral_density(exp_p, r), r0) ≈
            -neutral_density(exp_p, r0) / 0.25
        @test ForwardDiff.derivative(r -> neutral_density(pl_p, r), r0) ≈
            -2.0 * neutral_density(pl_p, r0) / r0
        @test ForwardDiff.derivative(r -> neutral_density(ch_p, r), r0) ≈
            -2.0 * neutral_density(ch_p, r0) / (r0 * r0)
        @test ForwardDiff.derivative(r -> neutral_density(ep, r), r0) ≈
            -neutral_density(ep, r0) / local_scale_height(ep, r0)

        # Smooth PlumeProfile gradient right ON the plume axis (no acos NaN!)
        g_axis = ForwardDiff.gradient(x -> neutral_density(plume, x), SVector(0.0, 0.0, -1.5))
        @test all(isfinite, g_axis)
        @test g_axis[1] == 0.0 && g_axis[2] == 0.0 && g_axis[3] > 0.0

        # Chapman & photo_attenuation derivatives vs finite differences
        fd_chap = (chapman_function(20.0, 0.5 + 1.0e-6) - chapman_function(20.0, 0.5 - 1.0e-6)) / 2.0e-6
        ad_chap = ForwardDiff.derivative(c -> chapman_function(20.0, c), 0.5)
        @test isapprox(ad_chap, fd_chap; rtol = 1.0e-6)

        pop_o = NeutralPopulation(exp_p; mass = 16.0, temperature = ConstantTemperature(0.01))
        exo_ad = ExosphereModel(
            pop_o; planet_radius = 1.0,
            optical_depth = OpticalDepth(; cross_sections = (0.05,), chapman = true),
        )
        x_ad = SVector(1.5, 0.3, 0.1)
        g_att = ForwardDiff.gradient(x -> photo_attenuation(exo_ad, x), x_ad)
        @test all(isfinite, g_att)
        fd_att_x = (
            photo_attenuation(exo_ad, x_ad + SVector(1.0e-6, 0.0, 0.0)) -
                photo_attenuation(exo_ad, x_ad - SVector(1.0e-6, 0.0, 0.0))
        ) / 2.0e-6
        @test isapprox(g_att[1], fd_att_x; rtol = 1.0e-5)

        # ForwardDiff through compute_exchange
        d_cx = ForwardDiff.derivative(
            vx -> compute_exchange(
                ResonantChargeExchange(1.0e-3),
                PlasmaState(5.0, SVector(vx, 0.0, 0.0), 0.1, 16.0),
                NeutralState(100.0, SVector(0.0, 0.0, 0.0), 0.01),
                16.0,
            ).plasma.dmom[1],
            -2.0,
        )
        @test isfinite(d_cx) && d_cx < 0.0

        # ForwardDiff through GriddedNeutralField trilinear interpolation
        g_lin = CartesianNeutralGrid((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), (4, 4, 4))
        f_lin = GriddedNeutralField(g_lin, 1; masses = (1.0,), kB = 1.0)
        for idx in CartesianIndices((4, 4, 4))
            xc = cell_center(g_lin, idx)
            f_lin.n[idx, 1] = 2.0 * xc[1] - 3.0 * xc[2] + 5.0 * xc[3] + 20.0
        end
        g_interp = ForwardDiff.gradient(x -> neutral_density(f_lin, x; species = 1), SVector(0.3, 0.4, -0.2))
        @test isapprox(g_interp, SVector(2.0, -3.0, 5.0); atol = 1.0e-12)
    end

    @testset "Unitful.jl Extension" begin
        # Direct Unitful arithmetic in source rates & conservative exchange
        q_u = photoionization_rate(2.0e-7u"s^-1", 1.0e6u"cm^-3", 0.5)
        @test isapprox(uconvert(u"cm^-3 * s^-1", q_u), 0.1u"cm^-3 * s^-1")
        r_cx_u = charge_exchange_rate(2.0e-15u"cm^2", 5.0u"cm^-3", 1.0e6u"cm^-3", 400.0u"km/s")
        @test isapprox(uconvert(u"cm^-3 * s^-1", r_cx_u), 0.4u"cm^-3 * s^-1")

        # UnitfulProfile & strip_units to code units
        up_exp = ExponentialProfile(1.0e6u"cm^-3", 3390.0u"km", 200.0u"km")
        @test isapprox(neutral_density(up_exp, 3590.0u"km"), 1.0e6 * exp(-1.0) * u"cm^-3")
        @test isapprox(local_scale_height(up_exp, 3590.0u"km"), 200.0u"km")

        scale = UnitScale(;
            length = 3390.0u"km", density = 1.0e6u"cm^-3", velocity = 100.0u"km/s",
            mass = 16.0u"u",
        )
        p_code = strip_units(up_exp, scale)
        @test isbits(p_code) && p_code isa ExponentialProfile{Float64}
        @test neutral_density(p_code, 3590.0 / 3390.0) ≈ exp(-1.0)
        @test to_code_units(scale, 3390.0u"km") ≈ 1.0
        @test isapprox(from_code_units(scale, 1.0, u"km"), 3390.0u"km")

        # NeutralPopulation with Unitful mass
        pop_u = NeutralPopulation(ExponentialProfile(1.0e12, 3.39e6, 2.0e5); mass = 16.0u"u")
        @test species_mass(pop_u) ≈ 16.0 * Exosphere.U_SI

        # Physical SI conservative exchange with Unitful quantities and kB = KB_SI
        p_si = PlasmaState(5.0u"cm^-3", SVector(-300.0u"km/s", 0.0u"km/s", 0.0u"km/s"), 1.0e5u"K", 16.0u"u")
        n_si = NeutralState(1.0e5u"cm^-3", SVector(0.0u"km/s", 0.0u"km/s", 0.0u"km/s"), 200.0u"K")
        ex_si = compute_exchange(
            ResonantChargeExchange(2.0e-19u"m^2"), p_si, n_si, 16.0u"u";
            kB = Exosphere.KB_SI * u"J/K",
        )
        @test ex_si.plasma.dmom == -ex_si.neutral.dmom
        @test ex_si.plasma.dE == -ex_si.neutral.dE
    end

    @testset "PlasmaPopulations.jl Extension" begin
        pp_o0 = PP.Particle("O", 0)
        pop_n = NeutralPopulation(
            pp_o0, ExponentialProfile(1.0e12, 3.39e6, 2.0e5);
            temperature = ConstantTemperature(200.0),
        )
        @test isbits(pop_n)
        @test species_mass(pop_n) ≈ pp_o0.m
        @test_throws ArgumentError NeutralPopulation(PP.Proton, ExponentialProfile(1.0, 1.0, 0.5))

        # Scaled Particle -> NeutralPopulation
        sc_pp = UnitScale(; length = 3.39e6, density = 1.0e6, velocity = 1.0e5, mass = Exosphere.MP_SI)
        pop_n_cd = NeutralPopulation(sc_pp, pp_o0, ExponentialProfile(1.0, 1.0, 0.1))
        @test species_mass(pop_n_cd) ≈ pp_o0.m / sc_pp.m0
        @test_throws ArgumentError NeutralPopulation(sc_pp, PP.Proton, ExponentialProfile(1.0, 1.0, 0.1))

        # Preset masses match PlasmaPopulations.Particle(formula, 0)
        mars_si = mars_exosphere()
        @test species_mass(mars_si, 1) ≈ PP.Particle("O", 0).m
        @test species_mass(mars_si, 3) ≈ PP.Particle("H", 0).m
        @test species_mass(venus_exosphere(), 1) ≈ PP.Particle("CO2", 0).m
        @test species_mass(comet_exosphere(), 1) ≈ PP.Particle("H2O", 0).m
        @test species_mass(ganymede_exosphere(), 1) ≈ PP.Particle("O2", 0).m

        # PlasmaPopulations.Population -> PlasmaState (SI Kelvin & scaled code units)
        pp_ion_pop = PP.Population(PP.Proton, PP.BiMaxwellian; T = 10.0, n = 5.0e6, vd_para = -4.0e5)
        ps = PlasmaState(pp_ion_pop)
        @test ps.n ≈ 5.0e6
        @test ps.m ≈ PP.Proton.m
        @test ps.u ≈ SVector(0.0, 0.0, -4.0e5)
        @test ps.T ≈ (10.0 * Exosphere.E_SI) / Exosphere.KB_SI
        ps_cd = PlasmaState(sc_pp, pp_ion_pop)
        @test ps_cd.n ≈ 5.0e6 / sc_pp.n0
        @test ps_cd.T ≈ (10.0 * Exosphere.E_SI) / sc_pp.T0
    end

    @testset "Type Stability (@inferred) & Zero-Allocation Hot Paths" begin
        exp32 = ExponentialProfile(10.0f0, 1.0f0, 0.5f0; FT = Float32)
        pl32 = PowerLawProfile(10.0f0, 1.0f0, 2.0f0; FT = Float32)
        ch32 = ChamberlainProfile(10.0f0, 1.0f0, 2.0f0; FT = Float32)
        @test (@inferred neutral_density(exp32, 1.5f0)) isa Float32
        @test (@inferred local_scale_height(exp32, 1.5f0)) ≈ 0.5f0
        @test (@inferred neutral_density(pl32, 2.0f0)) ≈ 2.5f0
        @test (@inferred neutral_density(ch32, 2.0f0)) ≈ 10.0f0 * exp(-1.0f0)
        @test (@inferred photoionization_rate(1.0f-6, 100.0f0)) isa Float32
        @test (@inferred charge_exchange_rate(2.0f-19, 5.0f0, 100.0f0, 4.0f5)) isa Float32

        for k in (0.0, 1.0, 2.0, 2.5, 3.0, 4.0)
            pk = PowerLawProfile(8.0, 1.0, k)
            @test neutral_density(pk, 2.0) ≈ 8.0 * 0.5^k
        end

        ep = HaserProfile(; n0 = 4.0, r0 = 1.0, H = 0.5, center = (1.0, 0.0, 0.0), power = 0.0)
        @test (@inferred ep(1.5)) isa Float64
        @test (@inferred ep(1.5, 0.2)) isa Float64
        @test (@inferred ep(1.5, 0.2, -0.1)) isa Float64

        pop1 = NeutralPopulation(ExponentialProfile(100.0, 1.0, 0.2); mass = 16.0, temperature = ConstantTemperature(0.01))
        pop2 = NeutralPopulation(PowerLawProfile(10.0, 1.0, 2.0); mass = 1.0, temperature = ConstantTemperature(0.01))
        pop3 = NeutralPopulation(ChamberlainProfile(50.0, 1.0, 1.5); mass = 4.0, temperature = ConstantTemperature(0.01))
        sc = ShadowCylinder(; solar_dir = (1.0, 0.0, 0.0), radius = 1.0, half_height = 5.0)
        od_pl = OpticalDepth(; cross_sections = (0.05, 0.01, 0.02), chapman = false)
        od_ch = OpticalDepth(; cross_sections = (0.05, 0.01, 0.02), chapman = true)
        exo_sc = ExosphereModel(pop1, pop2, pop3; planet_radius = 1.0, shadow = sc, inner_radius = 1.0)
        exo_od = ExosphereModel(pop1, pop2, pop3; planet_radius = 1.0, optical_depth = od_pl, inner_radius = 1.0)
        exo_ch = ExosphereModel(pop1, pop2, pop3; planet_radius = 1.0, optical_depth = od_ch, inner_radius = 1.0)

        x_day = SVector(1.5, 0.0, 0.0)
        x_night = SVector(-1.5, 0.5, 0.0)
        x_graz = SVector(-1.5, 1.2, 0.0)
        x_term = SVector(-0.15, 1.5, 0.0)

        @test (@inferred shadow_factor(sc, x_night)) == 0.0
        @test (@inferred neutral_density(exo_ch, 1.5; species = 1)) isa Float64
        @test (@inferred neutral_density(exo_ch, 1.5)) isa Float64
        @test (@inferred local_scale_height(exo_ch, 1.5; species = 1)) isa Float64
        @test (@inferred chapman_function(20.0, 0.7)) isa Float64
        @test (@inferred chapman_function(20.0, -0.1)) isa Float64
        @test (@inferred photo_attenuation(exo_sc, x_night, hypot(x_night...))) == 0.0
        @test (@inferred photo_attenuation(exo_od, x_day, 1.5)) isa Float64
        @test (@inferred photo_attenuation(exo_od, x_graz, hypot(x_graz...))) isa Float64
        @test (@inferred photo_attenuation(exo_ch, x_day, 1.5)) isa Float64
        @test (@inferred photo_attenuation(exo_ch, x_term, hypot(x_term...))) isa Float64

        sumN = zeros(3)
        sumNA = zeros(3)
        @test (@inferred integrate_exosphere_box!(sumN, sumNA, exo_ch, x_day, SVector(0.2, 0.2, 0.2), 0, 1.0)) isa Float64

        @test _alloc_shadow_factor(sc, x_night) == 0
        @test _alloc_exo_component_density(exo_ch, 1.5, 2) == 0
        @test _alloc_exo_density(exo_ch, 1.5) == 0
        @test _alloc_exo_scale_height(exo_ch, 1.5, 3) == 0
        @test _alloc_chapman(20.0, -0.1) == 0
        @test _alloc_photo_attenuation(exo_sc, x_night, hypot(x_night...)) == 0
        @test _alloc_photo_attenuation(exo_od, x_day, 1.5) == 0
        @test _alloc_photo_attenuation(exo_od, x_graz, hypot(x_graz...)) == 0
        @test _alloc_photo_attenuation(exo_ch, x_day, 1.5) == 0
        @test _alloc_photo_attenuation(exo_ch, x_term, hypot(x_term...)) == 0
        @test _alloc_integrate_box!(sumN, sumNA, exo_ch, x_day, SVector(0.2, 0.2, 0.2), 0, 1.0) == 0
        @test _alloc_integrate_box!(sumN, sumNA, exo_ch, SVector(1.05, 0.1, 0.0), SVector(0.4, 0.4, 0.4), 0, 1.0) == 0
        @test _alloc_integrate_box!(sumN, sumNA, exo_ch, SVector(1.05, 0.1, 0.0), SVector(0.4, 0.4, 0.0), 0, 1.0) == 0
        @test _alloc_photoionization_rate(1.0e-6, 100.0, 0.85) == 0
        @test _alloc_charge_exchange_rate(2.0e-19, 5.0, 100.0, 4.0e5) == 0

        # Tuple-backed & homogeneous vector ExosphereModel zero-alloc & @inferred checks
        exo_tup = exo_ch
        @test isbits(exo_tup)
        @test (@inferred neutral_density(exo_tup, 1.5)) isa Float64
        @test (@inferred neutral_state(exo_tup, x_day; species = 1)) isa NeutralState{Float64, Float64, Float64}
        ion = PlasmaState(5.0, SVector(-2.0, 0.0, 0.0), 0.1, 16.0)
        ch_pair = (Photoionization(1.0e-6), ResonantChargeExchange(2.0e-3))
        @test (@inferred couple_point!(exo_tup, x_day, ch_pair, ion; species = 1)) isa MomentSource{Float64, Float64, Float64}
        @test _alloc_exo_density(exo_tup, 1.5) == 0
        @test _alloc_photo_attenuation(exo_tup, x_term, hypot(x_term...)) == 0
        @test _alloc_neutral_state(exo_tup, x_day, 1) == 0
        @test _alloc_couple_point!(exo_tup, x_day, ch_pair, ion, 1) == 0
        @test _alloc_integrate_box!(sumN, sumNA, exo_tup, x_day, SVector(0.2, 0.2, 0.2), 0, 1.0) == 0

        pop1b = NeutralPopulation(ExponentialProfile(10.0, 1.0, 0.5); mass = 1.0, temperature = ConstantTemperature(0.01))
        exo_vec_hom = ExosphereModel([pop1, pop1b]; planet_radius = 1.0)
        @test (@inferred neutral_density(exo_vec_hom, 1.5)) isa Float64
        @test _alloc_exo_density(exo_vec_hom, 1.5) == 0

        # M1A regressions: large-r/H Chapman dayside, planetary shadow, offset center, GriddedNeutralField OpticalDepth
        @test chapman_function(2.0e5, 1.0) ≈ 1.0
        @test photo_attenuation(exo_ch, SVector(-1.5, 0.0, 0.0)) ≈ od_ch.min_production
        exo_off = ExosphereModel(
            pop1;
            planet_radius = 1.0,
            center = (5.0, 0.0, 0.0),
            optical_depth = OpticalDepth(; cross_sections = (0.05,), chapman = true),
        )
        @test photo_attenuation(exo_off, SVector(3.5, 0.0, 0.0)) ≈ od_ch.min_production
        @test photo_attenuation(exo_off, SVector(6.5, 0.0, 0.0)) > 0.5
        sg = SphericalNeutralGrid(collect(1.0:0.5:3.0); ntheta = 4, nphi = 4, center = (10.0, 0.0, 0.0))
        gf = GriddedNeutralField(sg, 1; masses = (1.0,), attenuation = OpticalDepth(; cross_sections = (0.05,)), planet_radius = 1.0, kB = 1.0)
        gf.n .= 1.0
        @test neutral_state(gf, SVector(10.5, 0.0, 0.0)).n == 0.0
        @test isfinite(photo_attenuation(gf, SVector(12.0, 0.0, 0.0)))
    end

    @testset "M2C: Chamberlain Partition, Empirical Fits, Presets, 4-Species & Spherical CIC" begin
        # 1. Full Chamberlain (1963) partition function & KineticChamberlainProfile
        lc = 5.0
        zb_c, zs_c, ze_c = chamberlain_partition(lc, lc; include_satellite = true)
        @test zs_c == 0.0
        @test zb_c > 0.9 && ze_c > 0.0
        @test isapprox(zb_c + zs_c + ze_c, 0.5 * (1.0 + Exosphere._gamma_p_3_2(lc)); rtol = 1.0e-14)
        zb_ns, zs_ns, ze_ns = chamberlain_partition(2.0, lc; include_satellite = false)
        @test zs_ns == 0.0 && zb_ns > 0.0 && ze_ns > 0.0
        _, zs_s, _ = chamberlain_partition(2.0, lc; include_satellite = true)
        @test zs_s > 0.0

        # _erf_ad accuracy and ForwardDiff derivative check
        @test abs(Exosphere._erf_ad(0.0)) == 0.0
        @test isapprox(Exosphere._erf_ad(1.0), 0.8427007929497149; atol = 1.0e-13)
        @test isapprox(Exosphere._erf_ad(2.5), 0.999593047982555; atol = 1.0e-13)
        @test isapprox(ForwardDiff.derivative(Exosphere._erf_ad, 1.3), (2.0 / sqrt(π)) * exp(-1.3^2); rtol = 1.0e-12)
        @test isapprox(ForwardDiff.derivative(Exosphere._erf_ad, 2.5), (2.0 / sqrt(π)) * exp(-2.5^2); rtol = 1.0e-12)

        kch_raw = KineticChamberlainProfile(1.0e11, 1.0, 6.0; normalize_exobase = false)
        kch_norm = KineticChamberlainProfile(1.0e11, 1.0, 6.0; normalize_exobase = true)
        kch_nosat = KineticChamberlainProfile(1.0e11, 1.0, 6.0; include_satellite = false, normalize_exobase = true)
        @test neutral_density(kch_norm, 1.0) ≈ 1.0e11
        @test neutral_density(kch_norm, 2.0) < neutral_density(kch_norm, 1.0)
        @test neutral_density(kch_nosat, 2.0) < neutral_density(kch_norm, 2.0)
        @test neutral_density(kch_raw, 1.0) < 1.0e11
        r_test = 1.6
        d_kch = ForwardDiff.derivative(r -> neutral_density(kch_norm, r), r_test)
        @test isfinite(d_kch) && d_kch < 0.0
        @test isapprox(d_kch, -neutral_density(kch_norm, r_test) / local_scale_height(kch_norm, r_test); rtol = 1.0e-5)

        # Jeans escape flux
        phi_j1 = jeans_escape_flux(1.0e11, 2000.0, 5.0)
        phi_j2 = jeans_escape_flux(1.0e11, 300.0, Exosphere.MP_SI, 5.0)
        @test phi_j1 > 0.0 && phi_j2 > 0.0
        @test isapprox(phi_j1, 1.0e11 * 2000.0 / (2 * sqrt(π)) * 6.0 * exp(-5.0); rtol = 1.0e-14)

        # 2. Empirical fits (SI + UnitScale + ForwardDiff + ComputeExchange integration)
        ls_hh = lindsay_stebbings_cx(:H_H)
        ls_oo = lindsay_stebbings_cx(:O_O)
        @test ls_hh(4.0e5) > ls_hh(1.0e6) > 0.0
        @test ls_oo(1.0e5) > 0.0
        @test isfinite(ForwardDiff.derivative(ls_hh, 4.0e5))

        vor_o = voronov_ionization(:O)
        vor_h = voronov_ionization(:H)
        @test vor_o(1.0e5) > vor_o(1.0e4) > 0.0
        @test vor_h(2.0e5) > 0.0
        @test isfinite(ForwardDiff.derivative(vor_o, 1.5e5))

        sn_oo = schunk_nagy_momentum_transfer(:O_O)
        @test sn_oo(2000.0) > sn_oo(1000.0) > 0.0
        @test isfinite(ForwardDiff.derivative(sn_oo, 1500.0))

        sc_m = UnitScale(; length = 3.39e6, density = 1.0e6, velocity = 1.0e5, mass = 16 * Exosphere.U_SI)
        ls_code = lindsay_stebbings_cx(:O_O; scale = sc_m)
        vor_code = voronov_ionization(:O; scale = sc_m)
        sn_code = schunk_nagy_momentum_transfer(:O_O; scale = sc_m)
        @test ls_code(3.0) ≈ to_code_units(sc_m, ls_oo(3.0 * sc_m.v0), :cross_section)
        @test vor_code(0.5) ≈ to_code_units(sc_m, vor_o(from_code_units(sc_m, 0.5, :temperature)), :rate_coefficient)
        @test sn_code(0.5) ≈ to_code_units(sc_m, sn_oo(from_code_units(sc_m, 0.5, :temperature)), :rate_coefficient)

        # 3. Planetary presets (SI & UnitScale physical equivalence)
        for pfn in (mars_exosphere, venus_exosphere, earth_exosphere, comet_exosphere, ganymede_exosphere)
            exo_si = pfn()
            exo_cd = pfn(; scale = sc_m)
            @test isbits(exo_si) && isbits(exo_cd)
            @test exo_si.kB ≈ Exosphere.KB_SI
            @test exo_cd.kB == 1.0
            @test neutral_density(exo_si, 1.2 * exo_si.Rp) > 0.0
            @test neutral_density(exo_cd, 1.2 * exo_cd.Rp) > 0.0
            @test isfinite(photo_attenuation(exo_cd, SVector(1.5 * exo_cd.Rp, 0.0, 0.0)))
        end

        # Exact SI vs normalized physical equivalence on mars_exosphere()
        mars_si = mars_exosphere()
        mars_cd = mars_exosphere(; scale = sc_m)
        x_si = SVector(3.39e6 + 4.0e5, 2.0e5, 1.0e5)
        x_cd = x_si / sc_m.L0
        @test from_code_units(sc_m, neutral_density(mars_cd, x_cd), :density) ≈
            neutral_density(mars_si, x_si)
        @test photo_attenuation(mars_cd, x_cd) ≈ photo_attenuation(mars_si, x_si)

        ion_si = PlasmaState(5.0e6, SVector(-2.0e5, 3.0e4, 0.0), 1.0e5, 16.0 * Exosphere.U_SI)
        ion_cd = PlasmaState(
            to_code_units(sc_m, ion_si.n, :density),
            ion_si.u / sc_m.v0,
            to_code_units(sc_m, ion_si.T, :temperature),
            to_code_units(sc_m, ion_si.m, :mass),
        )
        ch_si = (Photoionization(2.0e-7), ResonantChargeExchange(lindsay_stebbings_cx(:O_O)))
        ch_cd = (
            Photoionization(to_code_units(sc_m, 2.0e-7, :frequency)),
            ResonantChargeExchange(lindsay_stebbings_cx(:O_O; scale = sc_m)),
        )
        src_si = couple_point!(mars_si, x_si, ch_si, ion_si; species = 1)
        src_cd = couple_point!(mars_cd, x_cd, ch_cd, ion_cd; species = 1)
        @test isapprox(from_code_units(sc_m, src_cd.dn, :number_rate), src_si.dn; rtol = 1.0e-12)
        @test isapprox(
            SVector(
                from_code_units(sc_m, src_cd.dmom[1], :momentum_rate),
                from_code_units(sc_m, src_cd.dmom[2], :momentum_rate),
                from_code_units(sc_m, src_cd.dmom[3], :momentum_rate),
            ),
            src_si.dmom;
            rtol = 1.0e-12,
        )
        @test isapprox(from_code_units(sc_m, src_cd.dE, :energy_rate), src_si.dE; rtol = 1.0e-12)

        # 4. Four-species NonResonantChargeExchange in couple_point! + SoA NeutralSourceBuffer
        g4 = CartesianNeutralGrid((-2.0, -2.0, -2.0), (0.5, 0.5, 0.5), (9, 9, 9))
        gf4 = GriddedNeutralField(g4, 2; masses = (16.0, 1.0), two_way = true, kB = 1.0)
        fill!(gf4.n, 50.0)
        fill!(gf4.u, SVector(0.1, 0.0, 0.0))
        fill!(gf4.T, 0.02)
        @test gf4.sources.dmom_x isa Array{Float64, 4}
        ion_hp = PlasmaState(4.0, SVector(-2.5, 0.3, 0.0), 0.2, 1.0)
        ch_nr = NonResonantChargeExchange(2.0e-3; E_defect = 0.02)
        res4 = couple_point!(gf4, SVector(0.3, -0.4, 0.2), ch_nr, ion_hp; species = 1, product_neutral_species = 2)
        @test res4.ion_loss.dn + res4.ion_gain.dn == 0.0
        @test sum(@view gf4.sources.dn[:, :, :, 1]) ≈ -res4.ion_gain.dn
        @test sum(@view gf4.sources.dn[:, :, :, 2]) ≈ -res4.ion_loss.dn
        @test sum(gf4.sources.dmom) ≈ -(res4.ion_loss.dmom + res4.ion_gain.dmom)
        @test sum(gf4.sources.dE) ≈ -(res4.ion_loss.dE + res4.ion_gain.dE) + (-res4.ion_loss.dn) * 0.02

        # 5. SphericalNeutralGrid cell_volume & volume-weighted conservative CIC deposition
        r_edg = collect(range(1.05, 2.95; length = 20))
        dr = 0.1
        r_lo_tot = r_edg[1] - 0.5 * dr
        r_hi_tot = r_edg[end] + 0.5 * dr
        v_exact = (4 * π / 3) * (r_hi_tot^3 - r_lo_tot^3)

        sg1 = SphericalNeutralGrid(r_edg; ntheta = 1, nphi = 1)
        @test sum(cell_volume(sg1, I) for I in CartesianIndices((length(r_edg),))) ≈ v_exact rtol = 1.0e-12
        sg2 = SphericalNeutralGrid(r_edg; ntheta = 12, nphi = 1)
        @test sum(cell_volume(sg2, I) for I in CartesianIndices((length(r_edg), 12))) ≈ v_exact rtol = 1.0e-12
        sg3 = SphericalNeutralGrid(r_edg; ntheta = 10, nphi = 16)
        @test sum(cell_volume(sg3, I) for I in CartesianIndices((length(r_edg), 10, 16))) ≈ v_exact rtol = 1.0e-12

        gf_sv = GriddedNeutralField(sg3, 1; masses = (16.0,), two_way = true, kB = 1.0)
        fill!(gf_sv.n, 50.0)
        fill!(gf_sv.T, 0.02)
        v_src = 0.25
        ion_sv = PlasmaState(4.0, SVector(-2.0, 0.3, 0.0), 0.1, 16.0)
        psrc_sv = couple_point!(
            gf_sv, SVector(1.5, 0.6, 0.4), (Photoionization(1.0e-5), ResonantChargeExchange(2.0e-3)),
            ion_sv; species = 1, source_volume = v_src,
        )
        tot_dn_sv = sum(gf_sv.sources.dn[I, 1] * cell_volume(sg3, I) for I in CartesianIndices((length(r_edg), 10, 16)))
        tot_dE_sv = sum(gf_sv.sources.dE[I, 1] * cell_volume(sg3, I) for I in CartesianIndices((length(r_edg), 10, 16)))
        @test isapprox(tot_dn_sv, -psrc_sv.dn * v_src; rtol = 1.0e-12)
        @test isapprox(tot_dE_sv, -psrc_sv.dE * v_src; rtol = 1.0e-12)
        reset_sources!(gf_sv)
        src_test = MomentSource(-2.5, SVector(1.2, -0.8, 0.5), -3.7)
        x_dep = SVector(1.43, 0.57, -0.31)
        deposit_neutral_source!(gf_sv, x_dep, src_test, 1; source_volume = v_src)
        dn_int = sum(gf_sv.sources.dn[I, 1] * cell_volume(sg3, I) for I in CartesianIndices((length(r_edg), 10, 16)))
        dmom_int = sum(gf_sv.sources.dmom[I, 1] * cell_volume(sg3, I) for I in CartesianIndices((length(r_edg), 10, 16)))
        dE_int = sum(gf_sv.sources.dE[I, 1] * cell_volume(sg3, I) for I in CartesianIndices((length(r_edg), 10, 16)))
        @test dn_int ≈ v_src * src_test.dn rtol = 1.0e-12
        @test dmom_int ≈ v_src * src_test.dmom rtol = 1.0e-12
        @test dE_int ≈ v_src * src_test.dE rtol = 1.0e-12
    end

    @testset "Zero-dep CPU atomic add" begin
        # Before loading Atomix, CPU Array and CPU SubArray views use Core.Intrinsics.atomic_pointerreplace
        @test Base.get_extension(Exosphere, :ExosphereAtomixExt) === nothing
        a64 = zeros(Float64, 4)
        a32 = zeros(Float32, 4)
        a16 = zeros(Float16, 4)
        @test _alloc_atomic_add!(a64, 2, 1.5) == 0
        @test _alloc_atomic_add!(a32, 2, 1.5f0) == 0
        @test _alloc_atomic_add!(a16, 2, Float16(1.5)) == 0
        @test a64[2] == 3.0
        @test a32[2] == 3.0f0
        @test a16[2] == Float16(3.0)

        a_thr = zeros(Float64, 1)
        Threads.@threads for _ in 1:1000
            Exosphere._atomic_add_linear!(a_thr, 1, 1.0)
        end
        @test a_thr[1] == 1000.0

        # Contiguous and strided/sliced CPU SubArray views
        v_contig = view(zeros(Float64, 4), 1:4)
        v_strided = view(zeros(Float64, 4, 3), 1:2:4, 2)
        @test _alloc_atomic_add!(v_contig, 3, 1.25) == 0
        @test _alloc_atomic_add!(v_strided, 2, 2.5) == 0
        @test v_contig[3] == 2.5
        @test v_strided[2] == 5.0

        v_thr = view(zeros(Float64, 2), 2:2)
        Threads.@threads for _ in 1:1000
            Exosphere._atomic_add_linear!(v_thr, 1, 1.0)
        end
        @test v_thr[1] == 1000.0

        # Non-Array, non-SubArray IEEEFloat storage requires Atomix before extension loads
        w = _TestAtomicVec(zeros(Float64, 4))
        err = try
            Exosphere._atomic_add_linear!(w, 2, 1.5)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Atomix", sprint(showerror, err))
    end
end

using Atomix: Atomix

@testset "ExosphereAtomixExt" begin
    ext = Base.get_extension(Exosphere, :ExosphereAtomixExt)
    @test ext !== nothing
    @test check_no_implicit_imports(ext; skip = (Base, Core)) === nothing
    @test check_no_stale_explicit_imports(ext) === nothing
    Aqua.test_ambiguities(Exosphere)
    w = _TestAtomicVec(zeros(Float64, 4))
    Exosphere._atomic_add_linear!(w, 2, 1.5)
    @test w[2] == 1.5
end
