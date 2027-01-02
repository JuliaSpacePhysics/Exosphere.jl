using BenchmarkTools
using Exosphere
using Exosphere: CartesianNeutralGrid, GriddedNeutralField, HaserProfile,
    chapman_function, charge_exchange_rate, integrate_exosphere_box!,
    local_scale_height, photoionization_rate, reset_sources!, sample_to_grid!,
    shadow_factor
using Random: MersenneTwister
using StaticArrays

const SUITE = BenchmarkGroup()

let
    exp_p = ExponentialProfile(10.0, 1.0, 0.5)
    pl_p = PowerLawProfile(10.0, 1.0, 2.0)
    ch_p = ChamberlainProfile(10.0, 1.0, 2.0)
    ep = HaserProfile(; n0 = 4.0, r0 = 1.0, H = 0.5, center = (1.0, 0.0, 0.0), power = 0.0)
    haser = HaserProfile(; n0 = 9.0, r0 = 1.0, H = Inf, power = 2.0)

    pop1 = NeutralPopulation(
        ExponentialProfile(100.0, 1.0, 0.2);
        mass = 16.0,
        temperature = 0.01,
    )
    pop2 = NeutralPopulation(
        PowerLawProfile(10.0, 1.0, 2.0);
        mass = 1.0,
        temperature = 0.01,
    )
    pop3 = NeutralPopulation(
        ChamberlainProfile(50.0, 1.0, 1.5);
        mass = 4.0,
        temperature = 0.01,
    )

    sc = ShadowCylinder(; solar_dir = (1.0, 0.0, 0.0), radius = 1.0, half_height = 5.0)
    od_plain = OpticalDepth(;
        cross_sections = (0.05, 0.01, 0.02),
        solar_dir = (1.0, 0.0, 0.0),
        chapman = false,
    )
    od_chapman = OpticalDepth(;
        cross_sections = (0.05, 0.01, 0.02),
        solar_dir = (1.0, 0.0, 0.0),
        chapman = true,
    )

    exo_shadow = ExosphereModel(pop1, pop2, pop3; planet_radius = 1.0, shadow = sc, inner_radius = 1.0, kB = 1.0)
    exo_optical = ExosphereModel(pop1, pop2, pop3; planet_radius = 1.0, optical_depth = od_plain, inner_radius = 1.0, kB = 1.0)
    exo_chapman = ExosphereModel(pop1, pop2, pop3; planet_radius = 1.0, optical_depth = od_chapman, inner_radius = 1.0, kB = 1.0)
    exo_tuple = exo_chapman
    exo_ray = ExosphereModel(
        pop1, pop2, pop3;
        planet_radius = 1.0,
        attenuation = RayOpticalDepth(;
            cross_sections = (0.05, 0.01, 0.02), s_max = 6.0, planet_radius = 1.0, n_quad = 8,
        ),
        kB = 1.0,
    )

    x_day = SVector{3, Float64}(1.5, 0.0, 0.0)
    r_day = hypot(x_day[1], x_day[2], x_day[3])
    x_night = SVector{3, Float64}(-1.5, 0.5, 0.0)
    r_night = hypot(x_night[1], x_night[2], x_night[3])
    x_grazing = SVector{3, Float64}(-1.5, 1.2, 0.0)
    r_grazing = hypot(x_grazing[1], x_grazing[2], x_grazing[3])
    x_term = SVector{3, Float64}(-0.15, 1.5, 0.0)
    r_term = hypot(x_term[1], x_term[2], x_term[3])

    # 1. Neutral density profiles
    SUITE["profiles"] = BenchmarkGroup(["profiles"])
    SUITE["profiles"]["exponential_density"] = @benchmarkable neutral_density($exp_p, 1.5)
    SUITE["profiles"]["exponential_scale_height"] = @benchmarkable local_scale_height($exp_p, 1.5)
    SUITE["profiles"]["powerlaw_density"] = @benchmarkable neutral_density($pl_p, 2.0)
    SUITE["profiles"]["chamberlain_density"] = @benchmarkable neutral_density($ch_p, 2.0)
    SUITE["profiles"]["exosphere_profile_3d"] = @benchmarkable $ep(1.5, 0.2, -0.1)
    SUITE["profiles"]["haser_profile_3d"] = @benchmarkable $haser(3.0, 0.5, -0.2)
    SUITE["profiles"]["exo_density_3comp"] = @benchmarkable neutral_density($exo_chapman, 1.5)
    SUITE["profiles"]["exo_density_3comp_tuple"] = @benchmarkable neutral_density($exo_tuple, 1.5)

    # 2. Shadow & EUV optical-depth / Chapman / Ray attenuation
    SUITE["attenuation"] = BenchmarkGroup(["attenuation"])
    SUITE["attenuation"]["shadow_factor_day"] = @benchmarkable shadow_factor($sc, $x_day)
    SUITE["attenuation"]["shadow_factor_night"] = @benchmarkable shadow_factor($sc, $x_night)
    SUITE["attenuation"]["chapman_day"] = @benchmarkable chapman_function(20.0, 0.7)
    SUITE["attenuation"]["chapman_terminator"] = @benchmarkable chapman_function(20.0, -0.1)
    SUITE["attenuation"]["photo_attenuation_shadow"] = @benchmarkable photo_attenuation(
        $exo_shadow, $x_night, $r_night,
    )
    SUITE["attenuation"]["photo_attenuation_optical_day"] = @benchmarkable photo_attenuation(
        $exo_optical, $x_day, $r_day,
    )
    SUITE["attenuation"]["photo_attenuation_optical_grazing"] = @benchmarkable photo_attenuation(
        $exo_optical, $x_grazing, $r_grazing,
    )
    SUITE["attenuation"]["photo_attenuation_chapman_day"] = @benchmarkable photo_attenuation(
        $exo_chapman, $x_day, $r_day,
    )
    SUITE["attenuation"]["photo_attenuation_chapman_terminator"] = @benchmarkable photo_attenuation(
        $exo_chapman, $x_term, $r_term,
    )
    SUITE["attenuation"]["photo_attenuation_chapman_tuple"] = @benchmarkable photo_attenuation(
        $exo_tuple, $x_term, $r_term,
    )
    SUITE["attenuation"]["photo_attenuation_ray8_day"] = @benchmarkable photo_attenuation(
        $exo_ray, $x_day,
    )

    # 3. Ion-neutral source rates, VDF sampling & one-way vs two-way coupling
    pts = [
        SVector{3, Float64}(
            1.4 * cos(0.00628 * i),
            1.4 * sin(0.00628 * i),
            0.2 * sin(0.01256 * i),
        ) for i in 1:1000
    ]
    ion = PlasmaState(5.0, SVector(-2.0, 0.3, 0.0), 0.1, 16.0)
    channels = (Photoionization(1.0e-6), ResonantChargeExchange(2.0e-3))
    rng = MersenneTwister(123)

    grid = CartesianNeutralGrid((-2.0, -2.0, -2.0), (0.25, 0.25, 0.25), (17, 17, 17))
    field_2way = GriddedNeutralField(grid, exo_tuple; two_way = true)
    sample_to_grid!(field_2way, exo_tuple)

    SUITE["sources"] = BenchmarkGroup(["sources"])
    SUITE["sources"]["photoionization_rate"] = @benchmarkable photoionization_rate(1.0e-6, 100.0, 0.85)
    SUITE["sources"]["charge_exchange_rate"] = @benchmarkable charge_exchange_rate(2.0e-19, 5.0, 100.0, 4.0e5)
    SUITE["sources"]["batch_photoionization_1000"] = @benchmarkable begin
        s = 0.0
        @inbounds for x in $pts
            r = hypot(x[1], x[2], x[3])
            n = neutral_density($exo_chapman, r)
            att = photo_attenuation($exo_chapman, x, r)
            s += photoionization_rate(1.0e-6, n, att)
        end
        s
    end
    SUITE["sources"]["couple_point_1way_tuple"] = @benchmarkable couple_point!(
        $exo_tuple, $x_day, $channels, $ion; species = 1,
    )
    SUITE["sources"]["couple_point_2way_cic"] = @benchmarkable couple_point!(
        $field_2way, $x_day, $channels, $ion; species = 1,
    ) setup = reset_sources!($field_2way)
    SUITE["sources"]["sample_velocity"] = @benchmarkable sample_velocity($rng, $exo_tuple, $x_day; species = 1)

    # 4. Adaptive octree dual-cell box quadrature
    sumN = zeros(3)
    sumNA = zeros(3)
    SUITE["quadrature"] = BenchmarkGroup(["quadrature"])
    SUITE["quadrature"]["box_exterior_3d"] = @benchmarkable integrate_exosphere_box!(
        $sumN, $sumNA, $exo_chapman, $(SVector{3, Float64}(1.5, 0.0, 0.0)),
        $(SVector{3, Float64}(0.2, 0.2, 0.2)), 0, 1.0,
    ) setup = (fill!($sumN, 0.0); fill!($sumNA, 0.0))
    SUITE["quadrature"]["box_exterior_3d_tuple"] = @benchmarkable integrate_exosphere_box!(
        $sumN, $sumNA, $exo_tuple, $(SVector{3, Float64}(1.5, 0.0, 0.0)),
        $(SVector{3, Float64}(0.2, 0.2, 0.2)), 0, 1.0,
    ) setup = (fill!($sumN, 0.0); fill!($sumNA, 0.0))
    SUITE["quadrature"]["box_straddling_3d"] = @benchmarkable integrate_exosphere_box!(
        $sumN, $sumNA, $exo_chapman, $(SVector{3, Float64}(1.05, 0.1, 0.0)),
        $(SVector{3, Float64}(0.4, 0.4, 0.4)), 0, 1.0,
    ) setup = (fill!($sumN, 0.0); fill!($sumNA, 0.0))
    SUITE["quadrature"]["box_straddling_2d"] = @benchmarkable integrate_exosphere_box!(
        $sumN, $sumNA, $exo_chapman, $(SVector{3, Float64}(1.05, 0.1, 0.0)),
        $(SVector{3, Float64}(0.4, 0.4, 0.0)), 0, 1.0,
    ) setup = (fill!($sumN, 0.0); fill!($sumNA, 0.0))
end
