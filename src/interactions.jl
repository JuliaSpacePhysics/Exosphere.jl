# ==============================================================================
# Conservative Charge-Neutral Interactions, Kinetic Kernels & Coupling Entry Point
# ==============================================================================

"""
    photoionization_rate(nu_photo::Number, neutral_n::Number, atten::Number = 1)

Local volumetric photoionization production rate `nu_photo * neutral_n * atten`.
"""
@inline function photoionization_rate(
        nu_photo::Number, neutral_n::Number, atten::Number = 1,
    )
    return nu_photo * neutral_n * atten
end

"""
    charge_exchange_rate(sigma_cx::Number, ion_n::Number, neutral_n::Number, v_rel::Number)

Local resonant charge-exchange collision rate `sigma_cx * ion_n * neutral_n * v_rel`.
"""
@inline function charge_exchange_rate(
        sigma_cx::Number, ion_n::Number, neutral_n::Number, v_rel::Number,
    )
    return sigma_cx * ion_n * neutral_n * v_rel
end

Base.broadcastable(ch::AbstractInteractionChannel) = Ref(ch)

@inline _eval_rate_coeff(c::Number, ::Number) = c
@inline _eval_rate_coeff(f::F, arg::Number) where {F} = f(arg)

@inline _add_energy_shift(e::Number, ::Nothing, ::Number) = e
@inline _add_energy_shift(e::Number, delta::Number, rate::Number) = e + rate * delta

@inline _sub_energy_shift(e::Number, ::Nothing, ::Number) = e
@inline _sub_energy_shift(e::Number, delta::Number, rate::Number) = e - rate * delta

@inline function _needs_attenuation(::Type{T}) where {T <: AbstractInteractionChannel}
    return T <: Photoionization
end

@inline _needs_attenuation(::Type{Tuple{}}) = false

@inline function _needs_attenuation(::Type{T}) where {T <: Tuple}
    return _needs_attenuation(Base.tuple_type_head(T)) ||
        _needs_attenuation(Base.tuple_type_tail(T))
end

# ------------------------------------------------------------------------------
# Effective Relative Speed (Pauls et al. 1995)
# ------------------------------------------------------------------------------

"""
    effective_relative_speed(plasma::PlasmaState, neutral::NeutralState, m_n; kB = KB_SI)

Effective relative ion–neutral interaction speed combining bulk drift and thermal motions
(Pauls et al. 1995):

```math
v_{\\text{eff}} = \\sqrt{|\\mathbf{u}_i - \\mathbf{u}_n|^2
+ \\frac{8}{\\pi}\\left(\\frac{k_B T_i}{m_i} + \\frac{k_B T_n}{m_n}\\right)}.
```
"""
@inline @muladd function effective_relative_speed(
        plasma::PlasmaState, neutral::NeutralState, m_n::Number;
        kB::Union{Nothing, Number} = nothing,
    )
    du1 = plasma.u[1] - neutral.u[1]
    du2 = plasma.u[2] - neutral.u[2]
    du3 = plasma.u[3] - neutral.u[3]
    du2_sum = du1 * du1 + du2 * du2 + du3 * du3
    kb = _resolve_kb(kB, du1)
    vth_i2 = (kb * plasma.T) / plasma.m
    vth_n2 = (kb * neutral.T) / m_n
    c8pi = oftype(float(one(real(typeof(du1 / du1)))), 8 / π)
    v2 = du2_sum + c8pi * (vth_i2 + vth_n2)
    return v2 > zero(v2) ? sqrt(v2) : zero(du1)
end

# ------------------------------------------------------------------------------
# Interaction Channel Types (all isbits)
# ------------------------------------------------------------------------------

"""
    Photoionization(nu_photo; E_excess = nothing) <: AbstractInteractionChannel

Photoionization channel ``N + h\\nu \\to I^+ + e^-`` with unattenuated ionization frequency
`nu_photo` and optional photoelectron excess energy `E_excess` added to the plasma energy.
"""
struct Photoionization{TNu <: Number, TE <: Union{Nothing, Number}} <:
    AbstractInteractionChannel
    nu_photo::TNu
    E_excess::TE
end

Photoionization(nu_photo::Number; E_excess::Union{Nothing, Number} = nothing) =
    Photoionization{typeof(nu_photo), typeof(E_excess)}(nu_photo, E_excess)

"""
    ElectronImpactIonization(k_imp; E_ion = nothing) <: AbstractInteractionChannel

Electron-impact ionization channel ``N + e^- \\to I^+ + 2e^-`` with rate coefficient `k_imp`
(either a constant scalar or a callable `k_imp(T_e)`) and optional ionization energy loss
`E_ion` deducted from the plasma energy.
"""
struct ElectronImpactIonization{TK, TE <: Union{Nothing, Number}} <:
    AbstractInteractionChannel
    k_imp::TK
    E_ion::TE
end

ElectronImpactIonization(k_imp; E_ion::Union{Nothing, Number} = nothing) =
    ElectronImpactIonization{typeof(k_imp), typeof(E_ion)}(k_imp, E_ion)

"""
    ResonantChargeExchange(sigma_cx) <: AbstractInteractionChannel

Resonant charge-exchange channel ``A^+ + A \\to A + A^+`` with cross section `sigma_cx`
(scalar or callable `sigma_cx(v_eff)`). Conserves number (`dn = 0`), momentum, and total
energy exactly between plasma and neutral species.
"""
struct ResonantChargeExchange{TS} <: AbstractInteractionChannel
    sigma_cx::TS
end

"""
    NonResonantChargeExchange(sigma_cx; E_defect = nothing) <: AbstractInteractionChannel

Non-resonant charge-exchange channel ``A^+ + B \\to A + B^+`` with cross section `sigma_cx`
(scalar or callable `sigma_cx(v_eff)`) and optional energy defect `E_defect`.
"""
struct NonResonantChargeExchange{TS, TE <: Union{Nothing, Number}} <:
    AbstractInteractionChannel
    sigma_cx::TS
    E_defect::TE
end

NonResonantChargeExchange(sigma_cx; E_defect::Union{Nothing, Number} = nothing) =
    NonResonantChargeExchange{typeof(sigma_cx), typeof(E_defect)}(sigma_cx, E_defect)

"""
    NonResonantExchange(ion_loss, ion_gain, neutral_loss, neutral_gain)

Four-species conservation-law source bundle for ``A^+ + B \\to A + B^+``:
- `ion_loss`: loss from reactant ion ``A^+``
- `ion_gain`: production of product ion ``B^+``
- `neutral_loss`: loss from reactant neutral ``B``
- `neutral_gain`: production of product neutral ``A``
"""
struct NonResonantExchange{
        SIL <: MomentSource, SIG <: MomentSource, SNL <: MomentSource, SNG <: MomentSource,
    }
    ion_loss::SIL
    ion_gain::SIG
    neutral_loss::SNL
    neutral_gain::SNG
end

"""
    ElasticCollision(coeff; is_cross_section = true) <: AbstractInteractionChannel

Elastic ion–neutral momentum- and energy-transfer collision channel (Schunk & Nagy 2009)
for arbitrary ion/neutral mass ratio ``m_i / m_n``:
- `is_cross_section = true`: `coeff` is the momentum-transfer cross section
  ``\\sigma_{mt}`` (scalar or callable `coeff(v_eff)`), with symmetric rate factor
  ``C = \\frac{m_i m_n}{m_i + m_n} n_i n_n \\sigma_{mt} v_{\\text{eff}}``.
- `is_cross_section = false`: `coeff` is a collision-frequency coefficient ``k_{in}``
  (scalar or callable `coeff(T_eff)` such that ``\\nu_{in} = k_{in} n_n`` and
  ``C = m_i n_i n_n k_{in}``).
"""
struct ElasticCollision{TC} <: AbstractInteractionChannel
    coeff::TC
    is_cross_section::Bool
end

ElasticCollision(coeff; is_cross_section::Bool = true) =
    ElasticCollision{typeof(coeff)}(coeff, is_cross_section)

"""
    Recombination(alpha_rec; E_rad = nothing) <: AbstractInteractionChannel

Ion–electron recombination channel ``I^+ + e^- \\to N + h\\nu`` with recombination rate
coefficient `alpha_rec` (scalar or callable `alpha_rec(T_e)`) and optional radiated energy
loss `E_rad`.
"""
struct Recombination{TA, TE <: Union{Nothing, Number}} <: AbstractInteractionChannel
    alpha_rec::TA
    E_rad::TE
end

Recombination(alpha_rec; E_rad::Union{Nothing, Number} = nothing) =
    Recombination{typeof(alpha_rec), typeof(E_rad)}(alpha_rec, E_rad)

# ------------------------------------------------------------------------------
# Conservative Volumetric Exchange Evaluation (`compute_exchange`)
# ------------------------------------------------------------------------------

"""
    compute_exchange(channel, plasma::PlasmaState, neutral::NeutralState, m_n;
                     atten = 1, n_e = plasma.n, T_e = plasma.T, kB = KB_SI) -> CoupledExchange

Evaluate paired conservative plasma and neutral volumetric `MomentSource` terms for
one interaction channel or a `Tuple` of channels.
"""
@inline @muladd function compute_exchange(
        ch::Photoionization,
        ::PlasmaState,
        neutral::NeutralState,
        m_n::Number;
        atten::Number = 1,
        n_e::Number = 0,
        T_e::Number = 0,
        kB::Union{Nothing, Number} = nothing,
    )
    R = photoionization_rate(ch.nu_photo, neutral.n, atten)
    u2 = neutral.u[1] * neutral.u[1] + neutral.u[2] * neutral.u[2] +
        neutral.u[3] * neutral.u[3]
    half = oftype(float(one(real(typeof(atten / atten)))), 0.5)
    three_halves = oftype(half, 1.5)
    kb = _resolve_kb(kB, half)
    e_n = R * (half * m_n * u2 + three_halves * kb * neutral.T)
    dmom_n = (m_n * R) * neutral.u
    e_p = _add_energy_shift(e_n, ch.E_excess, R)
    return CoupledExchange(
        MomentSource(R, dmom_n, e_p),
        MomentSource(-R, -dmom_n, -e_n),
    )
end

@inline @muladd function compute_exchange(
        ch::ElectronImpactIonization,
        plasma::PlasmaState,
        neutral::NeutralState,
        m_n::Number;
        atten::Number = 1,
        n_e::Number = plasma.n,
        T_e::Number = plasma.T,
        kB::Union{Nothing, Number} = nothing,
    )
    k = _eval_rate_coeff(ch.k_imp, T_e)
    R = k * n_e * neutral.n
    u2 = neutral.u[1] * neutral.u[1] + neutral.u[2] * neutral.u[2] +
        neutral.u[3] * neutral.u[3]
    half = oftype(float(one(real(typeof(R / R)))), 0.5)
    three_halves = oftype(half, 1.5)
    kb = _resolve_kb(kB, half)
    e_n = R * (half * m_n * u2 + three_halves * kb * neutral.T)
    dmom = (m_n * R) * neutral.u
    e_p = _sub_energy_shift(e_n, ch.E_ion, R)
    return CoupledExchange(
        MomentSource(R, dmom, e_p),
        MomentSource(-R, -dmom, -e_n),
    )
end

@inline @muladd function compute_exchange(
        ch::ResonantChargeExchange,
        plasma::PlasmaState,
        neutral::NeutralState,
        m_n::Number;
        atten::Number = 1,
        n_e::Number = plasma.n,
        T_e::Number = plasma.T,
        kB::Union{Nothing, Number} = nothing,
    )
    v_eff = effective_relative_speed(plasma, neutral, m_n; kB = kB)
    σ = _eval_rate_coeff(ch.sigma_cx, v_eff)
    R = charge_exchange_rate(σ, plasma.n, neutral.n, v_eff)
    ui2 = plasma.u[1] * plasma.u[1] + plasma.u[2] * plasma.u[2] + plasma.u[3] * plasma.u[3]
    un2 = neutral.u[1] * neutral.u[1] + neutral.u[2] * neutral.u[2] +
        neutral.u[3] * neutral.u[3]
    half = oftype(float(one(real(typeof(v_eff / v_eff)))), 0.5)
    three_halves = oftype(half, 1.5)
    kb = _resolve_kb(kB, half)
    dmom_i = (m_n * R) * (neutral.u - plasma.u)
    dE_i = R * (half * m_n * (un2 - ui2) + three_halves * kb * (neutral.T - plasma.T))
    p_src = MomentSource(zero(R), dmom_i, dE_i)
    return CoupledExchange(p_src, -p_src)
end

"""
    compute_nonresonant_exchange(ch::NonResonantChargeExchange, plasma::PlasmaState,
                                 neutral::NeutralState, m_n; kB = KB_SI) -> NonResonantExchange

Compute the four-species conservative source terms for ``A^+ + B \\to A + B^+``.
"""
@inline @muladd function compute_nonresonant_exchange(
        ch::NonResonantChargeExchange,
        plasma::PlasmaState,
        neutral::NeutralState,
        m_n::Number;
        kB::Union{Nothing, Number} = nothing,
    )
    v_eff = effective_relative_speed(plasma, neutral, m_n; kB = kB)
    σ = _eval_rate_coeff(ch.sigma_cx, v_eff)
    R = charge_exchange_rate(σ, plasma.n, neutral.n, v_eff)
    ui2 = plasma.u[1] * plasma.u[1] + plasma.u[2] * plasma.u[2] + plasma.u[3] * plasma.u[3]
    un2 = neutral.u[1] * neutral.u[1] + neutral.u[2] * neutral.u[2] +
        neutral.u[3] * neutral.u[3]
    half = oftype(float(one(real(typeof(v_eff / v_eff)))), 0.5)
    three_halves = oftype(half, 1.5)
    kb = _resolve_kb(kB, half)
    mom_A = (plasma.m * R) * plasma.u
    e_A = R * (half * plasma.m * ui2 + three_halves * kb * plasma.T)
    mom_B = (m_n * R) * neutral.u
    e_B = R * (half * m_n * un2 + three_halves * kb * neutral.T)
    e_B_ion = _add_energy_shift(e_B, ch.E_defect, R)
    return NonResonantExchange(
        MomentSource(-R, -mom_A, -e_A),
        MomentSource(R, mom_B, e_B_ion),
        MomentSource(-R, -mom_B, -e_B),
        MomentSource(R, mom_A, e_A),
    )
end

@inline function compute_exchange(
        ch::NonResonantChargeExchange,
        plasma::PlasmaState,
        neutral::NeutralState,
        m_n::Number;
        atten::Number = 1,
        n_e::Number = plasma.n,
        T_e::Number = plasma.T,
        kB::Union{Nothing, Number} = nothing,
    )
    nr = compute_nonresonant_exchange(ch, plasma, neutral, m_n; kB = kB)
    return CoupledExchange(nr.ion_loss + nr.ion_gain, nr.neutral_loss + nr.neutral_gain)
end

@inline @muladd function compute_exchange(
        ch::ElasticCollision,
        plasma::PlasmaState,
        neutral::NeutralState,
        m_n::Number;
        atten::Number = 1,
        n_e::Number = plasma.n,
        T_e::Number = plasma.T,
        kB::Union{Nothing, Number} = nothing,
    )
    m_i = plasma.m
    m_tot = m_i + m_n
    C = if ch.is_cross_section
        v_eff = effective_relative_speed(plasma, neutral, m_n; kB = kB)
        σ = _eval_rate_coeff(ch.coeff, v_eff)
        ((m_i * m_n) / m_tot) * plasma.n * neutral.n * σ * v_eff
    else
        T_eff = (m_n * plasma.T + m_i * neutral.T) / m_tot
        k_in = _eval_rate_coeff(ch.coeff, T_eff)
        m_i * plasma.n * neutral.n * k_in
    end
    du = neutral.u - plasma.u
    dmom_i = C * du
    u_cm = (m_i * plasma.u + m_n * neutral.u) / m_tot
    work = u_cm[1] * du[1] + u_cm[2] * du[2] + u_cm[3] * du[3]
    kb = _resolve_kb(kB, C)
    dE_i = C * ((3 * kb * (neutral.T - plasma.T)) / m_tot + work)
    zero_dn = zero(C / m_tot)
    p_src = MomentSource(zero_dn, dmom_i, dE_i)
    return CoupledExchange(p_src, -p_src)
end

@inline @muladd function compute_exchange(
        ch::Recombination,
        plasma::PlasmaState,
        ::NeutralState,
        ::Number;
        atten::Number = 1,
        n_e::Number = plasma.n,
        T_e::Number = plasma.T,
        kB::Union{Nothing, Number} = nothing,
    )
    α = _eval_rate_coeff(ch.alpha_rec, T_e)
    R = α * plasma.n * n_e
    u2 = plasma.u[1] * plasma.u[1] + plasma.u[2] * plasma.u[2] + plasma.u[3] * plasma.u[3]
    half = oftype(float(one(real(typeof(R / R)))), 0.5)
    three_halves = oftype(half, 1.5)
    kb = _resolve_kb(kB, half)
    dmom = (plasma.m * R) * plasma.u
    e_p = R * (half * plasma.m * u2 + three_halves * kb * plasma.T)
    e_n = _sub_energy_shift(e_p, ch.E_rad, R)
    return CoupledExchange(
        MomentSource(-R, -dmom, -e_p),
        MomentSource(R, dmom, e_n),
    )
end

# Tuple-unrolled evaluation over multiple interaction channels (0 allocations)
@inline function compute_exchange(
        channels::Tuple{C},
        plasma::PlasmaState,
        neutral::NeutralState,
        m_n::Number;
        atten::Number = 1,
        n_e::Number = plasma.n,
        T_e::Number = plasma.T,
        kB::Union{Nothing, Number} = nothing,
    ) where {C <: AbstractInteractionChannel}
    return compute_exchange(
        channels[1], plasma, neutral, m_n; atten = atten, n_e = n_e, T_e = T_e, kB = kB,
    )
end

@inline function compute_exchange(
        channels::Tuple{C, Vararg{AbstractInteractionChannel}},
        plasma::PlasmaState,
        neutral::NeutralState,
        m_n::Number;
        atten::Number = 1,
        n_e::Number = plasma.n,
        T_e::Number = plasma.T,
        kB::Union{Nothing, Number} = nothing,
    ) where {C <: AbstractInteractionChannel}
    e1 = compute_exchange(
        channels[1], plasma, neutral, m_n; atten = atten, n_e = n_e, T_e = T_e, kB = kB,
    )
    e2 = compute_exchange(
        Base.tail(channels), plasma, neutral, m_n; atten = atten, n_e = n_e, T_e = T_e,
        kB = kB,
    )
    return e1 + e2
end

# ------------------------------------------------------------------------------
# Unified Coupling Entry Point (`couple_point!`)
# ------------------------------------------------------------------------------

"""
    couple_point!(model::AbstractNeutralModel, loc, channels, plasma::PlasmaState;
                  x = loc, t = nothing, species = 1, n_e = plasma.n, T_e = plasma.T,
                  source_volume = nothing, kB = nothing) -> MomentSource

Query `model` at location `loc` (spatial 3-vector or grid `CartesianIndex`), evaluate
`channels` (one interaction channel or a `Tuple` of channels), deposit the
conservative neutral feedback into `model` when enabled, and return the plasma
`MomentSource`. Pass `source_volume` on nonuniform grids to conserve volume-integrated
sources during CIC deposition. Defaults `kB` to `model`'s thermal convention (`KB_SI` for SI
models, `1` for normalized models).
"""
@inline function couple_point!(
        model::AbstractNeutralModel,
        loc,
        channels::Union{AbstractInteractionChannel, Tuple{Vararg{AbstractInteractionChannel}}},
        plasma::PlasmaState;
        x = loc,
        t = nothing,
        species::Integer = 1,
        product_neutral_species::Union{Nothing, Integer} = nothing,
        n_e::Number = plasma.n,
        T_e::Number = plasma.T,
        source_volume::Union{Nothing, Real} = nothing,
        kB::Union{Nothing, Number} = nothing,
    )
    kb = kB === nothing ? _model_kb(model) : kB
    ns = neutral_state(model, loc; t = t, species = species)
    m_n = species_mass(model, species)
    if channels isa NonResonantChargeExchange && product_neutral_species !== nothing
        nr = compute_nonresonant_exchange(channels, plasma, ns, m_n; kB = kb)
        deposit_neutral_source!(model, loc, nr.neutral_loss, species; source_volume = source_volume)
        deposit_neutral_source!(
            model, loc, nr.neutral_gain, Int(product_neutral_species);
            source_volume = source_volume,
        )
        return (ion_loss = nr.ion_loss, ion_gain = nr.ion_gain)
    end
    att = _needs_attenuation(typeof(channels)) ?
        photo_attenuation(model, x; t = t) : one(ns.n / one(ns.n))
    ex = compute_exchange(
        channels, plasma, ns, m_n; atten = att, n_e = n_e, T_e = T_e, kB = kb,
    )
    deposit_neutral_source!(model, loc, ex.neutral, species; source_volume = source_volume)
    return ex.plasma
end

# ------------------------------------------------------------------------------
# Empirical Cross-Section & Collision Rate Fits (isbits / AD-Safe)
# ------------------------------------------------------------------------------

"""
    LindsayStebbingsCX{FT<:AbstractFloat}
    LindsayStebbingsCX(a1, a2, a3; E_per_v2, area_scale = 1.0e-20, E_min = 1.0e-4, FT = Float64)

Lindsay & Stebbings (2005) analytic charge-exchange cross-section fit callable on `v_eff`:
``\\sigma(E) = (a_1 - a_2 \\ln E)^2 (1 - e^{-a_3 / E})^{4.5} \\times \\text{area\\_scale}``,
where ``E = \\text{E\\_per\\_v2} \\cdot v_{\\text{eff}}^2`` [keV].
"""
struct LindsayStebbingsCX{FT <: AbstractFloat}
    a1::FT
    a2::FT
    a3::FT
    E_per_v2::FT
    area_scale::FT
    E_min::FT
end

function LindsayStebbingsCX(
        a1::Real, a2::Real, a3::Real;
        E_per_v2::Real = 0.5 * MP_SI / (1.0e3 * E_SI),
        area_scale::Real = 1.0e-20,
        E_min::Real = 1.0e-4,
        FT::Type{<:AbstractFloat} = Float64,
    )
    return LindsayStebbingsCX{FT}(FT(a1), FT(a2), FT(a3), FT(E_per_v2), FT(area_scale), FT(E_min))
end

@inline @muladd function (f::LindsayStebbingsCX{FT})(v_eff::Real) where {FT}
    E_raw = f.E_per_v2 * (v_eff * v_eff)
    E = max(oftype(E_raw, f.E_min), E_raw)
    term = f.a1 - f.a2 * log(E)
    att = one(E) - exp(-f.a3 / E)
    att_pos = max(att, zero(att))
    att2 = att_pos * att_pos
    att45 = att2 * att2 * sqrt(att_pos)
    return (term * term) * att45 * f.area_scale
end

"""
    lindsay_stebbings_cx(pair::Symbol; scale = nothing, FT = Float64) -> LindsayStebbingsCX{FT}

Construct a Lindsay & Stebbings (2005) charge-exchange cross-section fit for resonant or
planetary pairs (`:H_H`, `:O_O`, `:He_He`, `:H_O`). Returns SI `m^2` vs `m/s` when
`scale === nothing`, or dimensionless code units when `scale isa UnitScale`.
"""
function lindsay_stebbings_cx(
        pair::Symbol;
        scale::Union{Nothing, UnitScale} = nothing,
        FT::Type{<:AbstractFloat} = Float64,
    )
    params = if pair === :H_H
        (4.15, 0.531, 67.3, 1.0 * U_SI)
    elseif pair === :O_O
        (3.16, 0.34, 85.0, 16.0 * U_SI)
    elseif pair === :He_He
        (2.5, 0.3, 90.0, 4.0 * U_SI)
    elseif pair === :H_O
        (2.0, 0.25, 100.0, 1.0 * U_SI)
    else
        throw(ArgumentError("lindsay_stebbings_cx: unknown pair :$pair (expected :H_H, :O_O, :He_He, :H_O)"))
    end
    a1, a2, a3, m_proj = params
    v0 = scale === nothing ? 1.0 : Float64(scale.v0)
    area = scale === nothing ? 1.0e-20 : 1.0e-20 * Float64(scale.n0 * scale.L0)
    e_per_v2 = (0.5 * m_proj * v0 * v0) / (1.0e3 * E_SI)
    return LindsayStebbingsCX(a1, a2, a3; E_per_v2 = e_per_v2, area_scale = area, FT = FT)
end

"""
    VoronovIonization{FT<:AbstractFloat}
    VoronovIonization(A, P, dE, X, K; T_to_eV = KB_SI / E_SI, rate_scale = 1.0e-6, FT = Float64)

Voronov (1997) electron-impact ionization rate coefficient fit callable on electron
temperature `T_e`:
``k(T_e) = A \\frac{1 + P\\sqrt{U}}{X + U} U^K e^{-U} \\cdot \\text{rate\\_scale}``, where
``U = \\Delta E / (T_e \\cdot \\text{T\\_to\\_eV})``.
"""
struct VoronovIonization{FT <: AbstractFloat}
    A::FT
    P::FT
    dE::FT
    X::FT
    K::FT
    T_to_eV::FT
    rate_scale::FT
end

function VoronovIonization(
        A::Real, P::Real, dE::Real, X::Real, K::Real;
        T_to_eV::Real = KB_SI / E_SI,
        rate_scale::Real = 1.0e-6,
        FT::Type{<:AbstractFloat} = Float64,
    )
    return VoronovIonization{FT}(
        FT(A), FT(P), FT(dE), FT(X), FT(K), FT(T_to_eV), FT(rate_scale),
    )
end

@inline @muladd function (f::VoronovIonization{FT})(T_e::Real) where {FT}
    Te_eV = T_e * f.T_to_eV
    Te_eV <= zero(Te_eV) && return zero(float(Te_eV))
    U = f.dE / Te_eV
    U >= oftype(U, 200) && return zero(float(Te_eV))
    su = sqrt(U)
    return f.A * ((one(U) + f.P * su) / (f.X + U)) * (U^f.K) * exp(-U) * f.rate_scale
end

"""
    voronov_ionization(species::Symbol; scale = nothing, FT = Float64) -> VoronovIonization{FT}

Construct a Voronov (1997) / space-physics electron-impact ionization rate coefficient for
`:H`, `:He`, `:O`, `:N`, `:CO2`, or `:H2O`. Inputs use Kelvin (`m^3/s` output) when
`scale === nothing`, or code units when `scale isa UnitScale`.
"""
function voronov_ionization(
        species::Symbol;
        scale::Union{Nothing, UnitScale} = nothing,
        FT::Type{<:AbstractFloat} = Float64,
    )
    params = if species === :H
        (2.91e-8, 0.0, 13.6, 0.232, 0.39)
    elseif species === :He
        (1.75e-8, 0.0, 24.6, 0.18, 0.35)
    elseif species === :O
        (3.59e-8, 0.073, 13.6, 0.34, 0.24)
    elseif species === :N
        (4.82e-8, 0.065, 14.5, 0.42, 0.24)
    elseif species === :CO2
        (7.7e-8, 0.0, 13.8, 0.29, 0.3)
    elseif species === :H2O
        (6.4e-8, 0.0, 12.6, 0.3, 0.3)
    else
        throw(ArgumentError("voronov_ionization: unknown species :$species"))
    end
    A, P, dE, X, K = params
    t_to_ev = scale === nothing ? (KB_SI / E_SI) : Float64(scale.T0 / E_SI)
    r_scl = scale === nothing ? 1.0e-6 : 1.0e-6 * Float64(scale.n0 * scale.t0)
    return VoronovIonization(A, P, dE, X, K; T_to_eV = t_to_ev, rate_scale = r_scl, FT = FT)
end

"""
    SchunkNagyMomentumTransfer{FT<:AbstractFloat}
    SchunkNagyMomentumTransfer(C_in, exponent; T_ref = 1.0, T_scale = 1.0, rate_scale = 1.0, FT = Float64)

Schunk & Nagy (2009) temperature-dependent ion-neutral momentum-transfer collision rate
coefficient callable on effective temperature `T_eff`:
``k_{in}(T_{\\text{eff}}) = C_{in} \\cdot (T_{\\text{eff}} \\cdot \\text{T\\_scale} / T_{\\text{ref}})^{\\alpha} \\cdot \\text{rate\\_scale}``.
"""
struct SchunkNagyMomentumTransfer{FT <: AbstractFloat}
    C_in::FT
    exponent::FT
    inv_T_ref::FT
    T_scale::FT
    rate_scale::FT
end

function SchunkNagyMomentumTransfer(
        C_in::Real, exponent::Real;
        T_ref::Real = 1.0,
        T_scale::Real = 1.0,
        rate_scale::Real = 1.0,
        FT::Type{<:AbstractFloat} = Float64,
    )
    return SchunkNagyMomentumTransfer{FT}(
        FT(C_in), FT(exponent), inv(FT(T_ref)), FT(T_scale), FT(rate_scale),
    )
end

@inline @muladd function (f::SchunkNagyMomentumTransfer{FT})(T_eff::Real) where {FT}
    T_phys = max(oftype(T_eff, 1.0e-12), T_eff * f.T_scale)
    ratio = T_phys * f.inv_T_ref
    return f.C_in * (ratio^f.exponent) * f.rate_scale
end

"""
    schunk_nagy_momentum_transfer(pair::Symbol; scale = nothing, FT = Float64)

Construct a Schunk & Nagy (2009) ion-neutral momentum-transfer collision coefficient for
`:O_O`, `:H_H`, `:O2_O2`, or `:CO2_CO2` (resonant/symmetric pairs with `T_ref = 1000 K`).
"""
function schunk_nagy_momentum_transfer(
        pair::Symbol;
        scale::Union{Nothing, UnitScale} = nothing,
        FT::Type{<:AbstractFloat} = Float64,
    )
    params = if pair === :O_O
        (3.67e-17, 0.5)   # m^3/s at T_ref = 1000 K scaled cleanly
    elseif pair === :H_H
        (2.65e-16, 0.5)
    elseif pair === :O2_O2
        (2.59e-17, 0.5)
    elseif pair === :CO2_CO2
        (2.85e-17, 0.5)
    else
        throw(ArgumentError("schunk_nagy_momentum_transfer: unknown pair :$pair"))
    end
    c_in, exp_v = params
    t_scale = scale === nothing ? 1.0 : Float64(scale.T0 / KB_SI)
    r_scl = scale === nothing ? 1.0 : Float64(scale.n0 * scale.t0)
    return SchunkNagyMomentumTransfer(
        c_in, exp_v; T_ref = 1000.0, T_scale = t_scale, rate_scale = r_scl, FT = FT,
    )
end

# ------------------------------------------------------------------------------
# Kinetic / Hybrid-PIC / DSMC Interaction Kernels
# ------------------------------------------------------------------------------

"""
    collision_probability(rate::Number, dt::Number)

Exact Poisson collision probability ``1 - \\exp(-\\text{rate} \\cdot \\Delta t)`` evaluated
accurately via `-expm1(-(rate * dt))`.
"""
@inline function collision_probability(rate::Number, dt::Number)
    x = rate * dt
    return x <= zero(x) ? zero(float(x)) : -expm1(-x)
end

"""
    particle_charge_exchange_rate(sigma_cx, neutral_n::Number, v_rel::Number)

Per-ion charge-exchange frequency ``\\nu_{\\text{cx}} = \\sigma_{\\text{cx}}(v_{\\text{rel}}) n_n v_{\\text{rel}}``.
`sigma_cx` may be a scalar cross section or a speed-dependent callable `sigma_cx(v_rel)`.
"""
@inline function particle_charge_exchange_rate(sigma_cx, neutral_n::Number, v_rel::Number)
    return _eval_rate_coeff(sigma_cx, v_rel) * neutral_n * v_rel
end

"""
    photoionization_creation_weight(nu_photo, neutral_n, atten, cell_vol, dt)

Total number of real photoions created inside a cell of volume `cell_vol` over timestep
`dt`: ``\\Delta N = \\nu_{\\text{photo}} n_n A V_{\\text{cell}} \\Delta t``.
"""
@inline function photoionization_creation_weight(
        nu_photo::Number, neutral_n::Number, atten::Number, cell_vol::Number, dt::Number,
    )
    return photoionization_rate(nu_photo, neutral_n, atten) * cell_vol * dt
end

"""
    charge_exchange_collision(pos, v_ion, m_ion, weight, v_neutral, species_id = Int32(1))

Perform a single resonant macroparticle charge-exchange event ``I^+ + N \\to N_{\\text{ENA}} + I^+_{\\text{new}}``.
Returns a named tuple `(ion_vel, ena, neutral_delta)` containing:
- `ion_vel::SVector{3}`: replacement ion velocity (`v_neutral`)
- `ena::NeutralParticle`: emitted energetic neutral atom carrying the incident ion velocity
- `neutral_delta::MomentSource`: exact integrated momentum and kinetic-energy delta
  transferred to the neutral population (`dn = 0`, exact conservation with the ion change).
"""
@inline @muladd function charge_exchange_collision(
        pos::SVector{3, <:Real},
        v_ion::SVector{3, <:Real},
        m_ion::Real,
        weight::Real,
        v_neutral::SVector{3, <:Real},
        species_id::Integer = Int32(1),
    )
    FT = float(
        promote_type(eltype(pos), eltype(v_ion), eltype(v_neutral), typeof(m_ion), typeof(weight)),
    )
    vi = SVector{3, FT}(FT(v_ion[1]), FT(v_ion[2]), FT(v_ion[3]))
    vn = SVector{3, FT}(FT(v_neutral[1]), FT(v_neutral[2]), FT(v_neutral[3]))
    mw = FT(m_ion) * FT(weight)
    vi2 = vi[1] * vi[1] + vi[2] * vi[2] + vi[3] * vi[3]
    vn2 = vn[1] * vn[1] + vn[2] * vn[2] + vn[3] * vn[3]
    dmom = mw * (vi - vn)
    dE = FT(0.5) * mw * (vi2 - vn2)
    ena = NeutralParticle{FT}(
        SVector{3, FT}(FT(pos[1]), FT(pos[2]), FT(pos[3])),
        vi, FT(m_ion), FT(weight), Int32(species_id),
    )
    return (ion_vel = vn, ena = ena, neutral_delta = MomentSource(zero(FT), dmom, dE))
end

"""
    sample_velocity([rng,] state::NeutralState, mass; kB = KB_SI) -> SVector{3}
    sample_velocity([rng,] model::AbstractNeutralModel, loc; t = nothing, species = 1, kB = nothing) -> SVector{3}

Draw a random neutral velocity from the local isotropic Maxwellian
``\\mathbf{v} = \\mathbf{u} + \\sqrt{k_B T / m}\\,\\boldsymbol{\\xi}`` with
``\\boldsymbol{\\xi} \\sim \\mathcal{N}(\\mathbf{0}, I)``. Returns `state.u` when
`state.T <= 0`. When called on a `model`, defaults `kB` to `model`'s thermal convention.
"""
@inline function sample_velocity(
        rng::AbstractRNG, state::NeutralState, mass::Real;
        kB::Union{Nothing, Number} = nothing,
    )
    FT = float(promote_type(eltype(state.u), typeof(state.T), typeof(mass)))
    u = SVector{3, FT}(FT(state.u[1]), FT(state.u[2]), FT(state.u[3]))
    state.T <= zero(state.T) && return u
    kb = _resolve_kb(kB, one(FT))
    σ = sqrt((kb * FT(state.T)) / FT(mass))
    return SVector{3, FT}(
        u[1] + σ * randn(rng, FT),
        u[2] + σ * randn(rng, FT),
        u[3] + σ * randn(rng, FT),
    )
end

@inline sample_velocity(
    state::NeutralState, mass::Real; kB::Union{Nothing, Number} = nothing,
) = sample_velocity(Random.default_rng(), state, mass; kB = kB)

@inline function sample_velocity(
        rng::AbstractRNG, model::AbstractNeutralModel, loc;
        t = nothing, species::Integer = 1, kB::Union{Nothing, Number} = nothing,
    )
    ns = neutral_state(model, loc; t = t, species = species)
    m = species_mass(model, species)
    kb = kB === nothing ? _model_kb(model) : kB
    return sample_velocity(rng, ns, m; kB = kb)
end

@inline sample_velocity(
    model::AbstractNeutralModel, loc;
    t = nothing, species::Integer = 1, kB::Union{Nothing, Number} = nothing,
) = sample_velocity(Random.default_rng(), model, loc; t = t, species = species, kB = kB)

"""
    sputtering_flux(ion_flux::Number, yield::Number)

Sputtered neutral surface flux ``\\Phi_n = Y \\, \\Phi_i`` produced by precipitating ion
flux `ion_flux` with sputtering yield `yield`.
"""
@inline sputtering_flux(ion_flux::Number, yield::Number) = ion_flux * yield
