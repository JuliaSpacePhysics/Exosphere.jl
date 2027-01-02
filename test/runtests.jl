using Adapt: Adapt
using Aqua: Aqua
using ExplicitImports: check_no_implicit_imports, check_no_stale_explicit_imports
using Exosphere
using Exosphere: CartesianNeutralGrid, GriddedNeutralField, HaserProfile,
    KineticChamberlainProfile, MomentSource, NeutralParticle, NeutralSourceBuffer,
    NeutralState, NoAttenuation, SphericalNeutralGrid, TimeDependentProfile,
    active_particles, cell_center, cell_volume, chamberlain_partition, chapman_function,
    charge_exchange_collision, charge_exchange_rate, collision_probability,
    compute_nonresonant_exchange, deposit_neutral_particle!, deposit_neutral_source!,
    effective_relative_speed, from_code_units, in_shadow, integrate_exosphere_box!,
    jeans_escape_flux, lindsay_stebbings_cx, local_scale_height, merge_sources!,
    n_components, neutral_particles, neutral_sources, neutral_temperature, neutral_velocity,
    particle_charge_exchange_rate, photoionization_creation_weight, photoionization_rate,
    reset_sources!, sample_to_grid!, schunk_nagy_momentum_transfer, shadow_factor,
    species_mass, sputtering_flux, strip_units, to_code_units, voronov_ionization
using ForwardDiff: ForwardDiff
using LinearAlgebra: dot, norm
import PlasmaPopulations as PP
using Random: MersenneTwister
using StaticArrays: SVector
using Statistics: mean
using Test
using Unitful: @u_str, uconvert

# Measure allocations after a warmup call, specializing on `f` and `args`.
@noinline function _allocs(f::F, args...) where {F}
    f(args...)
    return @allocated f(args...)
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

@testset "Exosphere.jl" begin
    @testset "Package hygiene" begin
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

    @testset "Profiles, kinematics & AD" begin
        # Validation
        @test_throws ArgumentError ExponentialProfile(-1.0, 1.0, 0.5)
        @test_throws ArgumentError ExponentialProfile(1.0, 0.0, 0.5)
        @test_throws ArgumentError ExponentialProfile(1.0, 1.0, 0.0)
        @test_throws ArgumentError PowerLawProfile(-1.0, 1.0, 2.0)
        @test_throws ArgumentError PowerLawProfile(1.0, 1.0, -0.5)
        @test_throws ArgumentError ChamberlainProfile(1.0, 1.0, Inf)
        @test_throws ArgumentError HaserProfile(; n0 = -1.0)
        @test_throws ArgumentError HaserProfile(; H = 0.0)
        @test_throws ArgumentError HaserProfile(; center = (NaN, 0.0, 0.0))

        # Radial profiles, surface clamping & H = Inf limit
        exp_p = ExponentialProfile(10.0, 1.0, 0.5)
        @test neutral_density(exp_p, 1.0) ≈ 10.0
        @test neutral_density(exp_p, 1.5) ≈ 10.0 * exp(-1.0)
        @test local_scale_height(exp_p, 2.0) ≈ 0.5
        exp_inf = ExponentialProfile(5.0, 1.0, Inf)
        @test neutral_density(exp_inf, 0.5) == 5.0
        @test neutral_density(exp_inf, 3.0) == 5.0
        @test local_scale_height(exp_inf, 2.0) == 0.0

        for k in (0.0, 1.0, 2.0, 2.5, 3.0, 4.0)
            pk = PowerLawProfile(8.0, 1.0, k)
            @test neutral_density(pk, 2.0) ≈ 8.0 * 0.5^k
        end
        pl_p = PowerLawProfile(10.0, 1.0, 2.0)
        @test neutral_density(pl_p, 0.8) == 10.0
        @test local_scale_height(pl_p, 2.0) ≈ 1.0

        ch_p = ChamberlainProfile(10.0, 1.0, 2.0)
        @test neutral_density(ch_p, 0.8) == 10.0
        @test neutral_density(ch_p, 2.0) ≈ 10.0 * exp(-1.0)
        @test local_scale_height(ch_p, 2.0) ≈ 2.0

        # HaserProfile (1D/2D/3D callable)
        ep = HaserProfile(; n0 = 4.0, r0 = 1.0, H = 0.5, center = (1.0, 0.0, 0.0), power = 0.0)
        @test ep(1.0) ≈ 4.0
        @test ep(2.5, 0.0) ≈ 4.0 * exp(-1.0)
        @test ep(1.0, 0.3, 0.4) ≈ 4.0
        haser = HaserProfile(; n0 = 9.0, r0 = 1.0, H = Inf, power = 2.0)
        @test haser(3.0, 0.0, 0.0) ≈ 1.0
        @test local_scale_height(HaserProfile(; n0 = 4.0, r0 = 1.5, H = 0.5, power = 2.0), 2.0) ≈
            inv(2.0 / 2.0 + inv(0.5))

        # 3D asymmetric, plume, composite, tabulated & time-dependent profiles
        base_exp = ExponentialProfile(100.0, 1.0, 0.2)
        dn = DayNightProfile(base_exp; solar_dir = (1.0, 0.0, 0.0), asymmetry = 0.5, min_factor = 0.2)
        @test neutral_density(dn, SVector(1.5, 0.0, 0.0)) ≈ 1.5 * neutral_density(base_exp, 1.5)
        @test neutral_density(dn, SVector(-1.5, 0.0, 0.0)) ≈ 0.5 * neutral_density(base_exp, 1.5)
        @test local_scale_height(dn, SVector(1.5, 0.0, 0.0)) ≈ 0.2

        plume = PlumeProfile(;
            n0 = 50.0, origin = (0.0, 0.0, -1.0), axis = (0.0, 0.0, -1.0),
            r0 = 0.1, H = 0.5, k = 2.0, opening_angle = 0.3,
        )
        @test neutral_density(plume, SVector(0.0, 0.0, -1.2)) > neutral_density(plume, SVector(0.1, 0.0, -1.2))
        @test neutral_density(plume, SVector(0.0, 0.0, 1.2)) == 0.0

        comp = CompositeProfile(ExponentialProfile(100.0, 1.0, 0.1), ExponentialProfile(5.0, 1.0, 1.0))
        n1, n2 = 100.0 * exp(-2.0), 5.0 * exp(-0.2)
        @test neutral_density(comp, 1.2) ≈ n1 + n2
        @test local_scale_height(comp, 1.2) ≈ (n1 + n2) / (n1 / 0.1 + n2 / 1.0)

        rs_s = SVector(1.0, 1.5, 2.0, 3.0)
        ns_s = SVector(100.0, 100.0 * exp(-1.0), 100.0 * exp(-2.0), 100.0 * exp(-4.0))
        tab = TabulatedRadialProfile(rs_s, ns_s; log_interp = true)
        @test neutral_density(tab, 1.25) ≈ 100.0 * exp(-0.5)
        @test local_scale_height(tab, 1.25) ≈ 0.5
        @test neutral_density(tab, 4.0) == 0.0

        td = TimeDependentProfile((x, t) -> (t === nothing ? 1.0 : 1.0 + t) * exp(-norm(x)))
        @test neutral_density(td, SVector(1.0, 0.0, 0.0); t = 2.0) ≈ 3.0 * exp(-1.0)

        # Chamberlain (1963) kinetic partition & Jeans escape
        lc = 5.0
        zb_c, zs_c, ze_c = chamberlain_partition(lc, lc; include_satellite = true)
        @test zs_c == 0.0 && zb_c > 0.9 && ze_c > 0.0
        @test isapprox(zb_c + zs_c + ze_c, 0.5 * (1.0 + Exosphere._gamma_p_3_2(lc)); rtol = 1.0e-14)
        _, zs_s, _ = chamberlain_partition(2.0, lc; include_satellite = true)
        @test zs_s > 0.0

        kch_norm = KineticChamberlainProfile(1.0e11, 1.0, 6.0; normalize_exobase = true)
        kch_nosat = KineticChamberlainProfile(1.0e11, 1.0, 6.0; include_satellite = false, normalize_exobase = true)
        @test neutral_density(kch_norm, 1.0) ≈ 1.0e11
        @test neutral_density(kch_nosat, 2.0) < neutral_density(kch_norm, 2.0) < 1.0e11
        @test isapprox(
            ForwardDiff.derivative(r -> neutral_density(kch_norm, r), 1.6),
            -neutral_density(kch_norm, 1.6) / local_scale_height(kch_norm, 1.6);
            rtol = 1.0e-5,
        )
        @test isapprox(
            jeans_escape_flux(1.0e11, 2000.0, 5.0),
            1.0e11 * 2000.0 / (2 * sqrt(π)) * 6.0 * exp(-5.0);
            rtol = 1.0e-14,
        )
        @test jeans_escape_flux(1.0e11, 300.0, Exosphere.MP_SI, 5.0) > 0.0

        # Velocity & temperature models + plain value constructors
        @test neutral_velocity(CorotationVelocity((0.0, 0.0, 2.0)), SVector(1.0, 0.0, 0.0)) == SVector(0.0, 2.0, 0.0)
        @test neutral_velocity(RadialOutflowVelocity(3.0), SVector(0.0, 2.0, 0.0)) ≈ SVector(0.0, 3.0, 0.0)
        @test neutral_velocity(RadialOutflowVelocity(3.0), SVector(0.0, 0.0, 0.0)) == SVector(0.0, 0.0, 0.0)
        dnt = DayNightTemperature(; T_day = 0.05, T_night = 0.01)
        @test neutral_temperature(dnt, SVector(2.0, 0.0, 0.0)) ≈ 0.05
        @test neutral_temperature(dnt, SVector(-2.0, 0.0, 0.0)) ≈ 0.01
        @test neutral_temperature(dnt, SVector(0.0, 2.0, 0.0)) ≈ 0.03

        # ForwardDiff analytic derivative checks
        @test ForwardDiff.derivative(r -> neutral_density(exp_p, r), 1.6) ≈ -neutral_density(exp_p, 1.6) / 0.5
        @test ForwardDiff.derivative(r -> neutral_density(pl_p, r), 1.6) ≈ -2.0 * neutral_density(pl_p, 1.6) / 1.6
        @test ForwardDiff.derivative(r -> neutral_density(ch_p, r), 1.6) ≈ -2.0 * neutral_density(ch_p, 1.6) / 1.6^2
        @test all(isfinite, ForwardDiff.gradient(x -> neutral_density(plume, x), SVector(0.05, 0.02, -1.25)))
    end

    @testset "ExosphereModel, attenuation & quadrature" begin
        @test_throws ArgumentError ShadowCylinder(; solar_dir = (0.0, 0.0, 0.0))
        @test_throws ArgumentError OpticalDepth(; cross_sections = [-0.1])
        @test_throws ArgumentError OpticalDepth(; cross_sections = [0.0, 0.0])
        @test_throws ArgumentError OpticalDepth(; cross_sections = [0.1], scale_heights = [1.0, 2.0])
        @test_throws ArgumentError OpticalDepth(; cross_sections = [0.1], min_production = 1.5)

        p1 = NeutralPopulation(ExponentialProfile(100.0, 1.0, 0.2); mass = 16.0, temperature = 0.01)
        p2 = NeutralPopulation(PowerLawProfile(10.0, 1.0, 2.0); mass = 1.0, temperature = 0.02)
        p_flat = NeutralPopulation(PowerLawProfile(10.0, 1.0, 0.0); mass = 1.0, temperature = 0.01)

        sc = ShadowCylinder(; solar_dir = (1.0, 0.0, 0.0), radius = 1.0, half_height = 5.0)
        od1 = OpticalDepth(; cross_sections = (0.05,), chapman = true)
        @test_throws ArgumentError ExosphereModel(p1; planet_radius = 1.0, shadow = sc, optical_depth = od1)
        @test_throws ArgumentError ExosphereModel(NeutralPopulation[]; planet_radius = 1.0)
        @test_throws ArgumentError ExosphereModel(p1, p2; planet_radius = 1.0, optical_depth = od1)
        @test_throws ArgumentError ExosphereModel(p_flat; planet_radius = 1.0, optical_depth = od1)

        # Unattenuated model & bounds
        exo_plain = ExosphereModel([p1]; planet_radius = 1.0, kB = 1.0)
        @test exo_plain.attenuation isa NoAttenuation
        @test photo_attenuation(exo_plain, SVector(-2.0, 0.0, 0.0), 2.0) == 1.0
        @test_throws BoundsError local_scale_height(exo_plain, 1.5; species = 0)
        @test_throws BoundsError local_scale_height(exo_plain, 1.5; species = 2)

        # ShadowCylinder
        @test shadow_factor(sc, 2.0, 0.0, 0.0) == 1.0
        @test shadow_factor(sc, -2.0, 0.5, 0.0) == 0.0
        @test shadow_factor(sc, -2.0, 1.5, 0.0) == 1.0
        @test shadow_factor(sc, -6.0, 0.5, 0.0) == 1.0
        @test in_shadow(sc, SVector(-2.0, 0.5, 0.0))

        # Tuple vs vector parity & Chapman optical depth
        od_ch = OpticalDepth(; cross_sections = (0.05, 0.01), chapman = true)
        exo_tup = ExosphereModel(p1, p2; planet_radius = 1.0, optical_depth = od_ch, kB = 1.0)
        exo_vec = ExosphereModel(NeutralPopulation[p1, p2]; planet_radius = 1.0, optical_depth = od_ch, kB = 1.0)
        @test isbits(exo_tup) && n_components(exo_tup) == 2
        @test neutral_density(exo_tup, 0.9; species = 1) == 0.0
        @test neutral_density(exo_tup, 1.0) ≈ 110.0
        x_q = SVector(1.4, 0.3, 0.0)
        r_q = norm(x_q)
        @test neutral_density(exo_tup, r_q) ≈ neutral_density(exo_vec, r_q)
        @test photo_attenuation(exo_tup, x_q, r_q) ≈ photo_attenuation(exo_vec, x_q, r_q)
        @test 0.0 < photo_attenuation(exo_tup, SVector(-1.5, 0.0, 0.0)) < photo_attenuation(exo_tup, SVector(1.5, 0.0, 0.0)) <= 1.0
        @test photo_attenuation(exo_tup, SVector(-1.5, 0.0, 0.0)) ≈ od_ch.min_production

        # Explicit scale_heights, chapman_component, plain optical depth & Chapman branches
        od_custom = OpticalDepth(; cross_sections = [0.05, 0.01], scale_heights = [0.4, nothing], chapman = true, chapman_component = 2)
        exo_custom = ExosphereModel(p1, p2; planet_radius = 1.0, optical_depth = od_custom, kB = 1.0)
        @test local_scale_height(exo_custom, 2.0; species = 1) ≈ 0.4
        @test local_scale_height(exo_custom, 2.0; species = 2) ≈ 1.0
        @test exo_custom.attenuation.chapman_component == 2

        od_cut = OpticalDepth(; cross_sections = [5.0], chapman = false, min_production = 1.0e-5, tau_cutoff = 2.0)
        exo_cut = ExosphereModel(p1; planet_radius = 1.0, optical_depth = od_cut, kB = 1.0)
        @test photo_attenuation(exo_cut, SVector(-1.5, 0.5, 0.0)) == 1.0e-5
        @test 1.0e-5 < photo_attenuation(exo_cut, SVector(-1.5, 2.3, 0.0)) < 1.0

        @test chapman_function(20.0, 0.7) > 1.0
        @test chapman_function(2.0e5, 1.0) ≈ 1.0
        @test chapman_function(20.0, -0.1) > 1.0
        @test chapman_function(25000.0, -0.95) == 0.0

        # RayOpticalDepth vs analytic vertical optical depth at subsolar point
        rod = RayOpticalDepth(; cross_sections = (0.05,), s_max = 8.0, planet_radius = 1.0, n_quad = 16)
        exo_ray = ExosphereModel(p1; planet_radius = 1.0, attenuation = rod, kB = 1.0)
        τ_exact = 100.0 * exp(-0.5 / 0.2) * 0.2 * 0.05
        @test isapprox(photo_attenuation(exo_ray, SVector(1.5, 0.0, 0.0)), exp(-τ_exact); rtol = 1.0e-3)
        @test photo_attenuation(exo_ray, SVector(-2.0, 0.0, 0.0)) ≈ rod.min_production

        # Offset planet center & ForwardDiff through photo_attenuation
        exo_off = ExosphereModel(
            NeutralPopulation(ExponentialProfile(100.0, 1.0, 0.2; center = (1.0, 0.0, 0.0)); mass = 16.0, temperature = 0.01);
            planet_radius = 1.0, center = (1.0, 0.0, 0.0), optical_depth = od1, kB = 1.0,
        )
        @test photo_attenuation(exo_off, SVector(2.5, 0.0, 0.0)) ≈ photo_attenuation(
            ExosphereModel(p1; planet_radius = 1.0, optical_depth = od1, kB = 1.0), SVector(1.5, 0.0, 0.0),
        )
        @test isfinite(ForwardDiff.derivative(x -> photo_attenuation(exo_tup, SVector(x, 0.4, 0.0)), 1.5))

        # Float32 model
        p32 = NeutralPopulation(ExponentialProfile(100.0f0, 1.0f0, 0.2f0; FT = Float32); mass = 16.0f0, temperature = 0.01f0)
        exo32 = ExosphereModel(p32; planet_radius = 1.0f0, optical_depth = OpticalDepth(; cross_sections = (0.05f0,), chapman = true, FT = Float32), kB = 1.0f0, FT = Float32)
        @test isbits(exo32) && (@inferred neutral_density(exo32, 1.5f0)) isa Float32
        @test (@inferred photo_attenuation(exo32, SVector(1.5f0, 0.0f0, 0.0f0), 1.5f0)) isa Float32

        # Adaptive box quadrature: interior cull, 2D straddle, 3D exterior, analytic sinh(b)/b
        sumN, sumNA = zeros(1), zeros(1)
        @test integrate_exosphere_box!(sumN, sumNA, exo_plain, SVector(0.2, 0.0, 0.0), SVector(0.2, 0.2, 0.2), 0, 1.0) == 0.0
        @test iszero(sumN) && iszero(sumNA)

        area_2d = integrate_exosphere_box!(sumN, sumNA, exo_plain, SVector(1.0, 0.0, 0.0), SVector(0.4, 0.4, 0.0), 0, 1.0)
        @test 0.0 < area_2d < 0.16 && sumN[1] > 0.0

        exo_wide = ExosphereModel(NeutralPopulation(ExponentialProfile(10.0, 1.0, 1.0); mass = 16.0); planet_radius = 1.0, kB = 1.0)
        fill!(sumN, 0.0); fill!(sumNA, 0.0)
        dx, dy, dz = 0.2, 1.0e-5, 1.0e-5
        vol = integrate_exosphere_box!(sumN, sumNA, exo_wide, SVector(2.0, 0.0, 0.0), SVector(dx, dy, dz), 0, 1.0)
        b = 0.5 * dx / 1.0
        @test vol ≈ dx * dy * dz
        @test isapprox(sumN[1], 10.0 * exp(-1.0) * (sinh(b) / b) * dx * dy * dz; rtol = 1.0e-9)
    end

    @testset "Interactions, empirical fits & sampling" begin
        plasma = PlasmaState(5.0, SVector(-2.0, 0.5, -0.3), 0.15, 16.0)
        neutral = NeutralState(100.0, SVector(0.1, 0.4, 0.0), 0.01)
        m_n = 16.0
        ion_h = PlasmaState(4.0, SVector(-3.0, 0.2, 0.0), 0.2, 1.0)

        # Photoionization & electron-impact ionization conservation
        ch_ph = Photoionization(1.0e-5; E_excess = 0.05)
        ex_ph = compute_exchange(ch_ph, plasma, neutral, m_n; atten = 0.8, kB = 1)
        R_ph = photoionization_rate(1.0e-5, neutral.n, 0.8)
        @test ex_ph.plasma.dn ≈ R_ph && ex_ph.plasma.dn + ex_ph.neutral.dn == 0.0
        @test norm(ex_ph.plasma.dmom + ex_ph.neutral.dmom) <= 1.0e-15
        @test isapprox(ex_ph.plasma.dE + ex_ph.neutral.dE, R_ph * 0.05; rtol = 1.0e-14)

        ch_imp = ElectronImpactIonization(Te -> 2.0e-4 * sqrt(Te); E_ion = 0.1)
        ex_imp = compute_exchange(ch_imp, plasma, neutral, m_n; n_e = 6.0, T_e = 0.25, kB = 1)
        @test ex_imp.plasma.dn + ex_imp.neutral.dn == 0.0
        @test isapprox(ex_imp.plasma.dE + ex_imp.neutral.dE, -ex_imp.plasma.dn * 0.1; rtol = 1.0e-14)

        # Resonant CX, elastic collision & equal-mass limit (σ_mt = 2 σ_cx)
        ex_cx = compute_exchange(ResonantChargeExchange(1.0e-3), plasma, neutral, m_n; kB = 1)
        ex_el = compute_exchange(ElasticCollision(2.0e-3; is_cross_section = true), plasma, neutral, m_n; kB = 1)
        @test ex_cx.plasma.dn == 0.0 && ex_cx.plasma.dmom == -ex_cx.neutral.dmom && ex_cx.plasma.dE == -ex_cx.neutral.dE
        @test isapprox(ex_el.plasma.dmom, ex_cx.plasma.dmom; rtol = 1.0e-14)
        @test isapprox(ex_el.plasma.dE, ex_cx.plasma.dE; rtol = 1.0e-14)
        ex_el_nu = compute_exchange(ElasticCollision(1.0e-4; is_cross_section = false), ion_h, neutral, m_n; kB = 1)
        @test ex_el_nu.plasma.dmom == -ex_el_nu.neutral.dmom && ex_el_nu.plasma.dE == -ex_el_nu.neutral.dE

        # Non-resonant 4-species CX & recombination conservation
        nr = compute_nonresonant_exchange(NonResonantChargeExchange(2.0e-3; E_defect = 0.02), ion_h, neutral, m_n; kB = 1)
        @test nr.ion_loss.dn + nr.ion_gain.dn == 0.0 && nr.neutral_loss.dn + nr.neutral_gain.dn == 0.0
        @test norm(nr.ion_loss.dmom + nr.ion_gain.dmom + nr.neutral_loss.dmom + nr.neutral_gain.dmom) <= 1.0e-12
        @test isapprox(nr.ion_loss.dE + nr.ion_gain.dE + nr.neutral_loss.dE + nr.neutral_gain.dE, -nr.ion_loss.dn * 0.02; rtol = 1.0e-12)

        ch_rec = Recombination(1.0e-5; E_rad = 0.03)
        ex_rec = compute_exchange(ch_rec, plasma, neutral, m_n; n_e = 5.0, T_e = 0.1, kB = 1)
        @test ex_rec.plasma.dn + ex_rec.neutral.dn == 0.0
        @test isapprox(ex_rec.plasma.dE + ex_rec.neutral.dE, ex_rec.plasma.dn * 0.03; rtol = 1.0e-12)

        # Tuple channels & ForwardDiff
        ex_all = compute_exchange((ch_ph, ch_rec), plasma, neutral, m_n; atten = 0.8, n_e = 5.0, T_e = 0.1, kB = 1)
        @test ex_all.plasma.dn ≈ ex_ph.plasma.dn + ex_rec.plasma.dn
        @test isfinite(ForwardDiff.derivative(vx -> compute_exchange(ResonantChargeExchange(1.0e-3), PlasmaState(5.0, SVector(vx, 0.0, 0.0), 0.1, 16.0), neutral, m_n; kB = 1).plasma.dmom[1], -2.0))

        # Float32 default kB does not widen to Float64
        p32 = PlasmaState(5.0f6, SVector(-2.0f5, 0.0f0, 0.0f0), 1.0f5, Float32(16 * Exosphere.U_SI))
        n32 = NeutralState(1.0f12, SVector(0.0f0, 0.0f0, 0.0f0), 200.0f0)
        @test (@inferred effective_relative_speed(p32, n32, Float32(16 * Exosphere.U_SI))) isa Float32
        @test (@inferred compute_exchange(ResonantChargeExchange(2.0f-19), p32, n32, Float32(16 * Exosphere.U_SI))).plasma.dE isa Float32

        # Empirical fits (SI, UnitScale, ForwardDiff)
        sc_m = UnitScale(; length = 3.39e6, density = 1.0e6, velocity = 1.0e5, mass = 16 * Exosphere.U_SI)
        ls_oo = lindsay_stebbings_cx(:O_O)
        vor_o = voronov_ionization(:O)
        sn_oo = schunk_nagy_momentum_transfer(:O_O)
        @test lindsay_stebbings_cx(:H_H)(4.0e5) > lindsay_stebbings_cx(:H_H)(1.0e6) > 0.0
        @test vor_o(1.0e5) > vor_o(1.0e4) > 0.0
        @test sn_oo(2000.0) > sn_oo(1000.0) > 0.0
        @test lindsay_stebbings_cx(:O_O; scale = sc_m)(3.0) ≈ to_code_units(sc_m, ls_oo(3.0 * sc_m.v0), :cross_section)
        @test voronov_ionization(:O; scale = sc_m)(0.5) ≈ to_code_units(sc_m, vor_o(from_code_units(sc_m, 0.5, :temperature)), :rate_coefficient)
        @test schunk_nagy_momentum_transfer(:O_O; scale = sc_m)(0.5) ≈ to_code_units(sc_m, sn_oo(from_code_units(sc_m, 0.5, :temperature)), :rate_coefficient)
        @test isfinite(ForwardDiff.derivative(ls_oo, 4.0e5)) && isfinite(ForwardDiff.derivative(vor_o, 1.5e5))

        # Kinetic / PIC helpers & native velocity sampling
        @test collision_probability(0.0, 0.1) == 0.0
        @test collision_probability(2.0, 0.5) ≈ 1.0 - exp(-1.0)
        @test particle_charge_exchange_rate(1.0e-3, 100.0, 5.0) ≈ 0.5
        @test photoionization_creation_weight(1.0e-5, 100.0, 0.8, 0.01, 2.0) ≈ 1.6e-5
        @test sputtering_flux(1.0e10, 0.05) ≈ 5.0e8
        v_i, v_n = SVector(-4.0, 1.0, 0.0), SVector(0.1, -0.2, 0.3)
        ev = charge_exchange_collision(SVector(1.5, 0.0, 0.0), v_i, 16.0, 2.5, v_n, 1)
        @test ev.ion_vel == v_n && ev.ena.vel == v_i
        @test ev.neutral_delta.dmom ≈ 16.0 * 2.5 * (v_i - v_n)
        @test ev.neutral_delta.dE ≈ 0.5 * 16.0 * 2.5 * (dot(v_i, v_i) - dot(v_n, v_n))

        @test_throws ArgumentError NeutralPopulation(ExponentialProfile(10.0, 1.0, 0.5); mass = -1.0)
        rng = MersenneTwister(42)
        pop_cold = NeutralPopulation(ExponentialProfile(10.0, 1.0, 0.5); mass = 16.0, velocity = (1.0, -2.0, 0.5))
        exo_cold = ExosphereModel(pop_cold; planet_radius = 1.0, kB = 1.0)
        @test sample_velocity(rng, exo_cold, SVector(1.5, 0.0, 0.0)) == SVector(1.0, -2.0, 0.5)

        pop_warm = NeutralPopulation(ExponentialProfile(10.0, 1.0, 0.5); mass = 16.0, velocity = (1.0, 0.5, -0.25), temperature = 0.08)
        exo_warm = ExosphereModel(pop_warm; planet_radius = 1.0, kB = 1.0)
        samples = [sample_velocity(rng, exo_warm, SVector(1.5, 0.0, 0.0)) for _ in 1:40_000]
        @test isapprox(mean(samples), SVector(1.0, 0.5, -0.25); atol = 5.0e-3)
        @test isapprox(mean(s -> sum(abs2, s - SVector(1.0, 0.5, -0.25)), samples), 3 * 0.08 / 16.0; rtol = 0.03)
        @test (@inferred sample_velocity(rng, n32, Float32(16 * Exosphere.U_SI))) isa SVector{3, Float32}
    end

    @testset "Presets & SI-normalized equivalence" begin
        sc_m = UnitScale(; length = 3.39e6, density = 1.0e6, velocity = 1.0e5, mass = 16 * Exosphere.U_SI)
        for pfn in (mars_exosphere, venus_exosphere, earth_exosphere, comet_exosphere, ganymede_exosphere)
            exo_si = pfn()
            exo_cd = pfn(; scale = sc_m)
            @test isbits(exo_si) && isbits(exo_cd)
            @test exo_si.kB ≈ Exosphere.KB_SI && exo_cd.kB == 1.0
            @test neutral_density(exo_si, 1.2 * exo_si.Rp) > 0.0
            @test neutral_density(exo_cd, 1.2 * exo_cd.Rp) > 0.0
            @test isfinite(photo_attenuation(exo_cd, SVector(1.5 * exo_cd.Rp, 0.0, 0.0)))
        end

        # Exact physical equivalence on mars_exosphere() (SI vs UnitScale)
        mars_si = mars_exosphere()
        mars_cd = mars_exosphere(; scale = sc_m)
        @test n_components(mars_si) == 3
        x_si = SVector(3.39e6 + 4.0e5, 2.0e5, 1.0e5)
        x_cd = x_si / sc_m.L0
        @test from_code_units(sc_m, neutral_density(mars_cd, x_cd), :density) ≈ neutral_density(mars_si, x_si)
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

        # Physical SI thermal speed on Mars cold O (200 K -> σ ≈ 322 m/s)
        rng = MersenneTwister(11)
        sigma_o = sqrt(Exosphere.KB_SI * 200.0 / species_mass(mars_si, 1))
        @test isapprox(sigma_o, 322.4; rtol = 0.01)
        si_samples = [sample_velocity(rng, mars_si, x_si; species = 1) for _ in 1:20_000]
        @test isapprox(mean(s -> sum(abs2, s), si_samples), 3 * sigma_o^2; rtol = 0.04)
    end

    @testset "GriddedNeutralField, feedback & atomics" begin
        pop_o = NeutralPopulation(
            ExponentialProfile(100.0, 1.0, 0.5);
            mass = 16.0, velocity = CorotationVelocity((0.0, 0.0, 0.05)), temperature = 0.02,
        )
        exo = ExosphereModel(
            pop_o; planet_radius = 1.0,
            shadow = ShadowCylinder(; solar_dir = (1.0, 0.0, 0.0), radius = 1.0), kB = 1.0,
        )

        # Cartesian grid, background fallback & mismatch checks
        grid3 = CartesianNeutralGrid((-2.0, -2.0, -2.0), (0.5, 0.5, 0.5), (9, 9, 9))
        @test isbits(grid3) && cell_volume(grid3) ≈ 0.125
        field_1way = GriddedNeutralField(grid3, 1; masses = (16.0,), background = exo, kB = 1.0)
        @test neutral_sources(field_1way) === nothing && neutral_particles(field_1way) === nothing
        sample_to_grid!(field_1way, exo)
        @test_throws ArgumentError sample_to_grid!(GriddedNeutralField(grid3, 1; masses = (16.0,)), exo)
        @test_throws ArgumentError sample_to_grid!(GriddedNeutralField(grid3, 1; masses = (1.0,), kB = 1.0), exo)
        x_node = cell_center(grid3, CartesianIndex(8, 5, 5))
        @test neutral_state(field_1way, x_node).n ≈ neutral_state(exo, x_node).n
        @test neutral_state(field_1way, SVector(5.0, 0.0, 0.0)).n ≈ neutral_state(exo, SVector(5.0, 0.0, 0.0)).n

        # Independent particle-only feedback
        field_ponly = GriddedNeutralField(grid3, 1; masses = (16.0,), two_way = false, particle_capacity = 8, kB = 1.0)
        @test neutral_sources(field_ponly) === nothing && neutral_particles(field_ponly) !== nothing
        deposit_neutral_source!(field_ponly, SVector(1.0, 0.0, 0.0), MomentSource(1.0, (0.0, 0.0, 0.0), 0.0), 1)
        deposit_neutral_particle!(field_ponly, NeutralParticle((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), 16.0, 1.0, 1))
        @test length(active_particles(neutral_particles(field_ponly))) == 1
        reset_sources!(field_ponly)
        @test isempty(active_particles(neutral_particles(field_ponly)))

        # Two-way CIC & matched-grid conservation + Adapt + buffer merge
        rod = RayOpticalDepth(; cross_sections = (0.01,), s_max = 4.0, planet_radius = 1.0, n_quad = 8)
        field_2way = GriddedNeutralField(grid3, exo; two_way = true, particle_capacity = 16, attenuation = rod)
        sample_to_grid!(field_2way, exo)
        x_pt = SVector(1.37, -0.22, 0.19)
        ion = PlasmaState(5.0, SVector(-2.0, 0.3, 0.0), 0.1, 16.0)
        channels = (Photoionization(1.0e-5), ResonantChargeExchange(2.0e-3))
        reset_sources!(field_2way)
        psrc = couple_point!(field_2way, x_pt, channels, ion; species = 1)
        sbuf = neutral_sources(field_2way)
        @test sum(sbuf.dn) ≈ -psrc.dn
        @test isapprox(sum(sbuf.dmom), -psrc.dmom; rtol = 1.0e-13)
        @test isapprox(sum(sbuf.dE), -psrc.dE; rtol = 1.0e-13)
        @test Adapt.adapt(Array, field_2way).n == field_2way.n

        reset_sources!(field_2way)
        idx = CartesianIndex(8, 5, 5)
        psrc_idx = couple_point!(field_2way, idx, channels, ion; species = 1)
        @test sbuf.dn[idx, 1] ≈ -psrc_idx.dn && sbuf.dmom[idx, 1] ≈ -psrc_idx.dmom

        buf_b = NeutralSourceBuffer(Float64, (9, 9, 9), 1)
        buf_b.dn[idx, 1] = 2.0
        merge_sources!(sbuf, buf_b)
        @test sbuf.dn[idx, 1] ≈ -psrc_idx.dn + 2.0

        # 4-species NonResonantChargeExchange in couple_point!
        gf4 = GriddedNeutralField(grid3, 2; masses = (16.0, 1.0), two_way = true, kB = 1.0)
        fill!(gf4.n, 50.0); fill!(gf4.u, SVector(0.1, 0.0, 0.0)); fill!(gf4.T, 0.02)
        res4 = couple_point!(
            gf4, SVector(0.3, -0.4, 0.2), NonResonantChargeExchange(2.0e-3; E_defect = 0.02),
            PlasmaState(4.0, SVector(-2.5, 0.3, 0.0), 0.2, 1.0); species = 1, product_neutral_species = 2,
        )
        @test sum(@view gf4.sources.dn[:, :, :, 1]) ≈ -res4.ion_gain.dn
        @test sum(@view gf4.sources.dn[:, :, :, 2]) ≈ -res4.ion_loss.dn
        @test sum(gf4.sources.dmom) ≈ -(res4.ion_loss.dmom + res4.ion_gain.dmom)

        # ForwardDiff through trilinear interpolation
        g_lin = CartesianNeutralGrid((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), (4, 4, 4))
        f_lin = GriddedNeutralField(g_lin, 1; masses = (1.0,), kB = 1.0)
        for I in CartesianIndices((4, 4, 4))
            xc = cell_center(g_lin, I)
            f_lin.n[I, 1] = 2.0 * xc[1] - 3.0 * xc[2] + 5.0 * xc[3] + 20.0
        end
        @test isapprox(
            ForwardDiff.gradient(x -> neutral_density(f_lin, x; species = 1), SVector(0.3, 0.4, -0.2)),
            SVector(2.0, -3.0, 5.0); atol = 1.0e-12,
        )

        # SphericalNeutralGrid cell_volume & source_volume-weighted conservative couple_point!
        r_edg = collect(range(1.05, 2.95; length = 20))
        v_exact = (4 * π / 3) * ((r_edg[end] + 0.05)^3 - (r_edg[1] - 0.05)^3)
        sg1 = SphericalNeutralGrid(r_edg; ntheta = 1, nphi = 1)
        sg3 = SphericalNeutralGrid(r_edg; ntheta = 10, nphi = 16)
        @test sum(cell_volume(sg1, I) for I in CartesianIndices((length(r_edg),))) ≈ v_exact rtol = 1.0e-12
        @test sum(cell_volume(sg3, I) for I in CartesianIndices((length(r_edg), 10, 16))) ≈ v_exact rtol = 1.0e-12

        gf_sv = GriddedNeutralField(sg3, 1; masses = (16.0,), two_way = true, kB = 1.0)
        fill!(gf_sv.n, 50.0); fill!(gf_sv.T, 0.02)
        v_src = 0.25
        psrc_sv = couple_point!(gf_sv, SVector(1.5, 0.6, 0.4), channels, ion; species = 1, source_volume = v_src)
        tot_dn_sv = sum(gf_sv.sources.dn[I, 1] * cell_volume(sg3, I) for I in CartesianIndices((length(r_edg), 10, 16)))
        tot_dE_sv = sum(gf_sv.sources.dE[I, 1] * cell_volume(sg3, I) for I in CartesianIndices((length(r_edg), 10, 16)))
        @test isapprox(tot_dn_sv, -psrc_sv.dn * v_src; rtol = 1.0e-12)
        @test isapprox(tot_dE_sv, -psrc_sv.dE * v_src; rtol = 1.0e-12)

        # Zero-dep CPU atomic add (before Atomix loads)
        @test Base.get_extension(Exosphere, :ExosphereAtomixExt) === nothing
        a64, a32, a16 = zeros(Float64, 4), zeros(Float32, 4), zeros(Float16, 4)
        @test _allocs(Exosphere._atomic_add_linear!, a64, 2, 1.5) == 0 && a64[2] == 3.0
        @test _allocs(Exosphere._atomic_add_linear!, a32, 2, 1.5f0) == 0 && a32[2] == 3.0f0
        @test _allocs(Exosphere._atomic_add_linear!, a16, 2, Float16(1.5)) == 0 && a16[2] == Float16(3.0)
        v_strided = view(zeros(Float64, 4, 3), 1:2:4, 2)
        @test _allocs(Exosphere._atomic_add_linear!, v_strided, 2, 2.5) == 0 && v_strided[2] == 5.0
        a_thr = zeros(Float64, 1)
        Threads.@threads for _ in 1:1000
            Exosphere._atomic_add_linear!(a_thr, 1, 1.0)
        end
        @test a_thr[1] == 1000.0
        @test_throws ArgumentError Exosphere._atomic_add_linear!(_TestAtomicVec(zeros(Float64, 4)), 2, 1.5)
    end

    @testset "Extensions (Unitful & PlasmaPopulations)" begin
        # Unitful
        @test isapprox(uconvert(u"cm^-3 * s^-1", photoionization_rate(2.0e-7u"s^-1", 1.0e6u"cm^-3", 0.5)), 0.1u"cm^-3 * s^-1")
        @test isapprox(uconvert(u"cm^-3 * s^-1", charge_exchange_rate(2.0e-15u"cm^2", 5.0u"cm^-3", 1.0e6u"cm^-3", 400.0u"km/s")), 0.4u"cm^-3 * s^-1")
        up_exp = ExponentialProfile(1.0e6u"cm^-3", 3390.0u"km", 200.0u"km")
        @test isapprox(neutral_density(up_exp, 3590.0u"km"), 1.0e6 * exp(-1.0) * u"cm^-3")
        @test isapprox(local_scale_height(up_exp, 3590.0u"km"), 200.0u"km")
        scale = UnitScale(; length = 3390.0u"km", density = 1.0e6u"cm^-3", velocity = 100.0u"km/s", mass = 16.0u"u")
        p_code = strip_units(up_exp, scale)
        @test isbits(p_code) && neutral_density(p_code, 3590.0 / 3390.0) ≈ exp(-1.0)
        @test to_code_units(scale, 3390.0u"km") ≈ 1.0
        @test isapprox(from_code_units(scale, 1.0, u"km"), 3390.0u"km")
        @test species_mass(NeutralPopulation(ExponentialProfile(1.0e12, 3.39e6, 2.0e5); mass = 16.0u"u")) ≈ 16.0 * Exosphere.U_SI

        ex_u = compute_exchange(
            ResonantChargeExchange(2.0e-19u"m^2"),
            PlasmaState(5.0u"cm^-3", SVector(-300.0u"km/s", 0.0u"km/s", 0.0u"km/s"), 1.0e5u"K", 16.0u"u"),
            NeutralState(1.0e5u"cm^-3", SVector(0.0u"km/s", 0.0u"km/s", 0.0u"km/s"), 200.0u"K"),
            16.0u"u"; kB = Exosphere.KB_SI * u"J/K",
        )
        @test ex_u.plasma.dmom == -ex_u.neutral.dmom && ex_u.plasma.dE == -ex_u.neutral.dE

        # PlasmaPopulations
        pp_o0 = PP.Particle("O", 0)
        pop_n = NeutralPopulation(pp_o0, ExponentialProfile(1.0e12, 3.39e6, 2.0e5); temperature = 200.0)
        @test isbits(pop_n) && species_mass(pop_n) ≈ pp_o0.m
        @test_throws ArgumentError NeutralPopulation(PP.Proton, ExponentialProfile(1.0, 1.0, 0.5))
        sc_pp = UnitScale(; length = 3.39e6, density = 1.0e6, velocity = 1.0e5, mass = Exosphere.MP_SI)
        @test species_mass(NeutralPopulation(sc_pp, pp_o0, ExponentialProfile(1.0, 1.0, 0.1))) ≈ pp_o0.m / sc_pp.m0
        @test_throws ArgumentError NeutralPopulation(sc_pp, PP.Proton, ExponentialProfile(1.0, 1.0, 0.1))

        mars_si = mars_exosphere()
        @test species_mass(mars_si, 1) ≈ PP.Particle("O", 0).m
        @test species_mass(mars_si, 3) ≈ PP.Particle("H", 0).m
        @test species_mass(venus_exosphere(), 1) ≈ PP.Particle("CO2", 0).m
        @test species_mass(comet_exosphere(), 1) ≈ PP.Particle("H2O", 0).m
        @test species_mass(ganymede_exosphere(), 1) ≈ PP.Particle("O2", 0).m

        pp_ion = PP.Population(PP.Proton, PP.BiMaxwellian; T = 10.0, n = 5.0e6, vd_para = -4.0e5)
        ps = PlasmaState(pp_ion)
        @test ps.n ≈ 5.0e6 && ps.m ≈ PP.Proton.m && ps.u ≈ SVector(0.0, 0.0, -4.0e5)
        @test ps.T ≈ (10.0 * Exosphere.E_SI) / Exosphere.KB_SI
        ps_cd = PlasmaState(sc_pp, pp_ion)
        @test ps_cd.n ≈ 5.0e6 / sc_pp.n0 && ps_cd.T ≈ (10.0 * Exosphere.E_SI) / sc_pp.T0
    end

    @testset "Type stability & zero allocations" begin
        pop1 = NeutralPopulation(ExponentialProfile(100.0, 1.0, 0.2); mass = 16.0, temperature = 0.01)
        pop2 = NeutralPopulation(PowerLawProfile(10.0, 1.0, 2.0); mass = 1.0, temperature = 0.01)
        pop3 = NeutralPopulation(ChamberlainProfile(50.0, 1.0, 1.5); mass = 4.0, temperature = 0.01)
        od_ch = OpticalDepth(; cross_sections = (0.05, 0.01, 0.02), chapman = true)
        exo = ExosphereModel(pop1, pop2, pop3; planet_radius = 1.0, optical_depth = od_ch, inner_radius = 1.0, kB = 1.0)
        x_day = SVector(1.5, 0.0, 0.0)
        x_term = SVector(-0.15, 1.5, 0.0)
        ion = PlasmaState(5.0, SVector(-2.0, 0.0, 0.0), 0.1, 16.0)
        ch_pair = (Photoionization(1.0e-6), ResonantChargeExchange(2.0e-3))
        rng = MersenneTwister(1)
        sumN, sumNA = zeros(3), zeros(3)

        @test (@inferred neutral_density(exo, 1.5)) isa Float64
        @test (@inferred neutral_state(exo, x_day; species = 1)) isa NeutralState{Float64, Float64, Float64}
        @test (@inferred photo_attenuation(exo, x_term, hypot(x_term...))) isa Float64
        @test (@inferred couple_point!(exo, x_day, ch_pair, ion; species = 1)) isa MomentSource{Float64, Float64, Float64}
        @test (@inferred sample_velocity(rng, exo, x_day; species = 1)) isa SVector{3, Float64}
        @test (@inferred integrate_exosphere_box!(sumN, sumNA, exo, x_day, SVector(0.2, 0.2, 0.2), 0, 1.0)) isa Float64

        @test _allocs(neutral_density, exo, 1.5) == 0
        @test _allocs(neutral_state, exo, x_day) == 0
        @test _allocs(photo_attenuation, exo, x_term, hypot(x_term...)) == 0
        @test _allocs(couple_point!, exo, x_day, ch_pair, ion) == 0
        @test _allocs(sample_velocity, rng, exo, x_day) == 0
        @test _allocs(integrate_exosphere_box!, sumN, sumNA, exo, x_day, SVector(0.2, 0.2, 0.2), 0, 1.0) == 0

        # Homogeneous vector ExosphereModel & two-way GriddedNeutralField zero-alloc
        pop1b = NeutralPopulation(ExponentialProfile(10.0, 1.0, 0.5); mass = 1.0, temperature = 0.01)
        exo_vec = ExosphereModel([pop1, pop1b]; planet_radius = 1.0, kB = 1.0)
        @test (@inferred neutral_density(exo_vec, 1.5)) isa Float64
        @test _allocs(neutral_density, exo_vec, 1.5) == 0

        grid3 = CartesianNeutralGrid((-2.0, -2.0, -2.0), (0.5, 0.5, 0.5), (9, 9, 9))
        field_2way = GriddedNeutralField(grid3, exo; two_way = true)
        sample_to_grid!(field_2way, exo)
        @test _allocs(couple_point!, field_2way, SVector(1.37, -0.22, 0.19), ch_pair, ion) == 0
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
