# ==============================================================================
# Planetary, Lunar & Cometary Exosphere Presets
# ==============================================================================

@inline _scale_len(x::Real, ::Nothing, ::Type{FT}) where {FT} = FT(x)
@inline _scale_len(x::Real, s::UnitScale, ::Type{FT}) where {FT} = FT(to_code_units(s, x, :length))

@inline _scale_den(x::Real, ::Nothing, ::Type{FT}) where {FT} = FT(x)
@inline _scale_den(x::Real, s::UnitScale, ::Type{FT}) where {FT} = FT(to_code_units(s, x, :density))

@inline _scale_temp(x::Real, ::Nothing, ::Type{FT}) where {FT} = FT(x)
@inline _scale_temp(x::Real, s::UnitScale, ::Type{FT}) where {FT} = FT(to_code_units(s, x, :temperature))

@inline _scale_vel(x::Real, ::Nothing, ::Type{FT}) where {FT} = FT(x)
@inline _scale_vel(x::Real, s::UnitScale, ::Type{FT}) where {FT} = FT(to_code_units(s, x, :velocity))

@inline _scale_sig(x::Real, ::Nothing, ::Type{FT}) where {FT} = FT(x)
@inline _scale_sig(x::Real, s::UnitScale, ::Type{FT}) where {FT} = FT(to_code_units(s, x, :cross_section))

# Private SI molecular/atomic masses [kg] (IUPAC 2021 standard weights * U_SI)
const _M_H = 1.008 * U_SI
const _M_O = 15.999 * U_SI
const _M_O2 = 2 * 15.999 * U_SI
const _M_H2O = (2 * 1.008 + 15.999) * U_SI
const _M_CO2 = (12.011 + 2 * 15.999) * U_SI

@inline _preset_kb(::Nothing, ::Type{FT}) where {FT} = FT(KB_SI)
@inline _preset_kb(::UnitScale, ::Type{FT}) where {FT} = one(FT)

@inline _scale_mass(m_si::Real, ::Nothing, ::Type{FT}) where {FT} = FT(m_si)
@inline _scale_mass(m_si::Real, s::UnitScale, ::Type{FT}) where {FT} = FT(to_code_units(s, m_si, :mass))

function _preset_center(center::NTuple{3, Real}, s::Union{Nothing, UnitScale}, ::Type{FT}) where {FT}
    return (
        _scale_len(center[1], s, FT),
        _scale_len(center[2], s, FT),
        _scale_len(center[3], s, FT),
    )
end

"""
    mars_exosphere(; scale = nothing, solar_dir = (1.0, 0.0, 0.0),
                     center = (0.0, 0.0, 0.0), FT = Float64) -> ExosphereModel

Construct an illustrative 3-component Martian exosphere preset (`R_M = 3390 km`) with
EUV Chapman optical-depth attenuation:
1. Cold thermal oxygen (`O`, exponential, 200 K)
2. Hot oxygen corona (`O`, exponential, 4000 K illustrative Maxwellian)
3. Atomic hydrogen (`H`, Chamberlain envelope, 250 K)

Uses SI units (m, m⁻³, K, kg) unless `scale::UnitScale` is provided.
"""
function mars_exosphere(;
        scale::Union{Nothing, UnitScale} = nothing,
        solar_dir::NTuple{3, Real} = (1.0, 0.0, 0.0),
        center::NTuple{3, Real} = (0.0, 0.0, 0.0),
        FT::Type{<:AbstractFloat} = Float64,
    )
    rm = _scale_len(3.39e6, scale, FT)
    c_vec = _preset_center(center, scale, FT)

    o_cold = ExponentialProfile(
        _scale_den(5.8e14, scale, FT), rm, _scale_len(1.06e4, scale, FT);
        center = c_vec, FT = FT,
    )
    o_hot = ExponentialProfile(
        _scale_den(5.23e10, scale, FT), rm, _scale_len(6.26e5, scale, FT);
        center = c_vec, FT = FT,
    )
    pop_o_cold = NeutralPopulation(
        o_cold;
        mass = _scale_mass(_M_O, scale, FT),
        temperature = ConstantTemperature(_scale_temp(200.0, scale, FT); FT = FT),
    )
    pop_o_hot = NeutralPopulation(
        o_hot;
        mass = _scale_mass(_M_O, scale, FT),
        temperature = ConstantTemperature(_scale_temp(4000.0, scale, FT); FT = FT),
    )

    h_prof = ChamberlainProfile(
        _scale_den(1.5e11, scale, FT), rm, _scale_len(2.59e6, scale, FT);
        center = c_vec, FT = FT,
    )
    pop_h = NeutralPopulation(
        h_prof;
        mass = _scale_mass(_M_H, scale, FT),
        temperature = ConstantTemperature(_scale_temp(250.0, scale, FT); FT = FT),
    )

    od = OpticalDepth(
        ;
        cross_sections = (
            _scale_sig(1.0e-21, scale, FT),
            _scale_sig(1.0e-21, scale, FT),
            _scale_sig(6.0e-22, scale, FT),
        ),
        solar_dir = solar_dir,
        chapman = true,
        chapman_component = 1,
        FT = FT,
    )
    return ExosphereModel(
        pop_o_cold, pop_o_hot, pop_h;
        planet_radius = rm, center = c_vec, optical_depth = od,
        kB = _preset_kb(scale, FT), FT = FT,
    )
end

"""
    venus_exosphere(; scale = nothing, solar_dir = (1.0, 0.0, 0.0),
                      center = (0.0, 0.0, 0.0), FT = Float64) -> ExosphereModel

Construct an illustrative Venusian exosphere preset (`CO2` thermal thermosphere + hot `O`
corona, `R_V = 6052 km`) with EUV optical-depth attenuation.
"""
function venus_exosphere(;
        scale::Union{Nothing, UnitScale} = nothing,
        solar_dir::NTuple{3, Real} = (1.0, 0.0, 0.0),
        center::NTuple{3, Real} = (0.0, 0.0, 0.0),
        FT::Type{<:AbstractFloat} = Float64,
    )
    rv = _scale_len(6.052e6, scale, FT)
    c_vec = _preset_center(center, scale, FT)

    pop_co2 = NeutralPopulation(
        ExponentialProfile(
            _scale_den(1.0e16, scale, FT), rv, _scale_len(8.0e3, scale, FT);
            center = c_vec, FT = FT,
        );
        mass = _scale_mass(_M_CO2, scale, FT),
        temperature = ConstantTemperature(_scale_temp(180.0, scale, FT); FT = FT),
    )
    pop_o = NeutralPopulation(
        ExponentialProfile(
            _scale_den(8.0e11, scale, FT), rv, _scale_len(4.0e5, scale, FT);
            center = c_vec, FT = FT,
        );
        mass = _scale_mass(_M_O, scale, FT),
        temperature = DayNightTemperature(
            ;
            T_day = _scale_temp(300.0, scale, FT),
            T_night = _scale_temp(120.0, scale, FT),
            solar_dir = solar_dir,
            center = c_vec,
            FT = FT,
        ),
    )
    od = OpticalDepth(
        ;
        cross_sections = (_scale_sig(2.5e-21, scale, FT), _scale_sig(1.0e-21, scale, FT)),
        solar_dir = solar_dir,
        chapman = true,
        chapman_component = 2,
        FT = FT,
    )
    return ExosphereModel(
        pop_co2, pop_o;
        planet_radius = rv, center = c_vec, optical_depth = od,
        kB = _preset_kb(scale, FT), FT = FT,
    )
end

"""
    earth_exosphere(; scale = nothing, solar_dir = (1.0, 0.0, 0.0),
                      center = (0.0, 0.0, 0.0), FT = Float64) -> ExosphereModel

Construct an Earth geocorona preset (Day-Night modulated Chamberlain `H` exosphere + `O`
thermosphere, `R_E = 6371 km`) with planetary shadow cylinder.
"""
function earth_exosphere(;
        scale::Union{Nothing, UnitScale} = nothing,
        solar_dir::NTuple{3, Real} = (1.0, 0.0, 0.0),
        center::NTuple{3, Real} = (0.0, 0.0, 0.0),
        FT::Type{<:AbstractFloat} = Float64,
    )
    re = _scale_len(6.371e6, scale, FT)
    c_vec = _preset_center(center, scale, FT)

    h_base = ChamberlainProfile(
        _scale_den(1.0e11, scale, FT), re, _scale_len(4.8e6, scale, FT);
        center = c_vec, FT = FT,
    )
    pop_h = NeutralPopulation(
        DayNightProfile(h_base; solar_dir = solar_dir, asymmetry = FT(0.35), min_factor = FT(0.4), center = c_vec, FT = FT);
        mass = _scale_mass(_M_H, scale, FT),
        temperature = ConstantTemperature(_scale_temp(1000.0, scale, FT); FT = FT),
    )
    pop_o = NeutralPopulation(
        ExponentialProfile(
            _scale_den(1.0e14, scale, FT), re, _scale_len(6.0e4, scale, FT);
            center = c_vec, FT = FT,
        );
        mass = _scale_mass(_M_O, scale, FT),
        temperature = ConstantTemperature(_scale_temp(900.0, scale, FT); FT = FT),
    )
    sc = ShadowCylinder(; solar_dir = solar_dir, radius = re, half_height = FT(50) * re, FT = FT)
    return ExosphereModel(
        pop_h, pop_o;
        planet_radius = re, center = c_vec, shadow = sc,
        kB = _preset_kb(scale, FT), FT = FT,
    )
end

"""
    comet_exosphere(; Q = 1.0e28, u_out = 800.0, scale_length = 1.0e8, r_nucleus = 2.0e3,
                      scale = nothing, center = (0.0, 0.0, 0.0), FT = Float64) -> ExosphereModel

Construct an expanding Haser-law cometary coma preset (`H2O` neutrals with radial outflow
`u_out`, `1 / r^2` geometric dilution, and photolytic scale length `scale_length`):
``n(r) = \\frac{Q}{4\\pi u_{\\text{out}} r^2} e^{-(r - r_{\\text{nuc}})/\\lambda}``.
"""
function comet_exosphere(;
        Q::Real = 1.0e28,
        u_out::Real = 800.0,
        scale_length::Real = 1.0e8,
        r_nucleus::Real = 2.0e3,
        scale::Union{Nothing, UnitScale} = nothing,
        center::NTuple{3, Real} = (0.0, 0.0, 0.0),
        FT::Type{<:AbstractFloat} = Float64,
    )
    rnuc_si = Float64(r_nucleus)
    n0_si = Float64(Q) / (4π * Float64(u_out) * rnuc_si * rnuc_si)
    rnuc = _scale_len(rnuc_si, scale, FT)
    c_vec = _preset_center(center, scale, FT)
    prof = ExosphereProfile(
        ;
        n0 = _scale_den(n0_si, scale, FT),
        r0 = rnuc,
        H = _scale_len(scale_length, scale, FT),
        power = FT(2),
        center = c_vec,
        FT = FT,
    )
    vel = RadialOutflowVelocity(_scale_vel(u_out, scale, FT); center = c_vec, FT = FT)
    pop = NeutralPopulation(
        prof;
        mass = _scale_mass(_M_H2O, scale, FT),
        velocity = vel,
        temperature = ConstantTemperature(_scale_temp(100.0, scale, FT); FT = FT),
    )
    return ExosphereModel(
        pop;
        planet_radius = rnuc, center = c_vec,
        kB = _preset_kb(scale, FT), FT = FT,
    )
end

"""
    ganymede_exosphere(; scale = nothing, solar_dir = (1.0, 0.0, 0.0),
                         center = (0.0, 0.0, 0.0), FT = Float64) -> ExosphereModel

Construct a Ganymede sputtered `O2` + dayside-modulated `H2O` exosphere preset
(`R_G = 2634 km`) with moon shadow cylinder.
"""
function ganymede_exosphere(;
        scale::Union{Nothing, UnitScale} = nothing,
        solar_dir::NTuple{3, Real} = (1.0, 0.0, 0.0),
        center::NTuple{3, Real} = (0.0, 0.0, 0.0),
        FT::Type{<:AbstractFloat} = Float64,
    )
    rg = _scale_len(2.634e6, scale, FT)
    c_vec = _preset_center(center, scale, FT)

    pop_o2 = NeutralPopulation(
        ExponentialProfile(
            _scale_den(1.0e14, scale, FT), rg, _scale_len(1.0e5, scale, FT);
            center = c_vec, FT = FT,
        );
        mass = _scale_mass(_M_O2, scale, FT),
        temperature = ConstantTemperature(_scale_temp(120.0, scale, FT); FT = FT),
    )
    h2o_base = ExponentialProfile(
        _scale_den(5.0e14, scale, FT), rg, _scale_len(6.0e4, scale, FT);
        center = c_vec, FT = FT,
    )
    pop_h2o = NeutralPopulation(
        DayNightProfile(h2o_base; solar_dir = solar_dir, asymmetry = FT(0.95), min_factor = FT(0.05), center = c_vec, FT = FT);
        mass = _scale_mass(_M_H2O, scale, FT),
        temperature = DayNightTemperature(
            ;
            T_day = _scale_temp(150.0, scale, FT),
            T_night = _scale_temp(80.0, scale, FT),
            solar_dir = solar_dir,
            center = c_vec,
            FT = FT,
        ),
    )
    sc = ShadowCylinder(; solar_dir = solar_dir, radius = rg, half_height = FT(30) * rg, FT = FT)
    return ExosphereModel(
        pop_o2, pop_h2o;
        planet_radius = rg, center = c_vec, shadow = sc,
        kB = _preset_kb(scale, FT), FT = FT,
    )
end
