# Profiles & EUV Attenuation

## Single-Component Radial Profiles

All radial profiles support [`neutral_density`](@ref) and `Exosphere.local_scale_height`
($H(r) = -1 / (d\ln n / dr)$):

- [`ExponentialProfile`](@ref): Hydrostatic isothermal envelope with constant scale height $H$:
  ```math
  n(r) = n_0 \exp\!\left(-\frac{\max(r - r_0, 0)}{H}\right), \qquad H_{\text{loc}}(r) = H.
  ```
  Setting `H = Inf` produces a constant density $n_0$ (`local_scale_height == 0`).
- [`PowerLawProfile`](@ref): Radial power-law envelope with exponent $k \ge 0$ (e.g., $k = 2$
  for radial outflow / Haser limit):
  ```math
  n(r) = n_0 \left(\frac{r_0}{\max(r, r_0)}\right)^k, \qquad H_{\text{loc}}(r) = \frac{r}{k}.
  ```
- [`ChamberlainProfile`](@ref): Classical exospheric hydrostatic distribution with scale
  parameter $H$:
  ```math
  n(r) = n_0 \exp\!\left(-H\left(\frac{1}{r_0} - \frac{1}{\max(r, r_0)}\right)\right), \qquad
  H_{\text{loc}}(r) = \frac{r^2}{H}.
  ```
- `Exosphere.HaserProfile`: Combined power-law and exponential (Haser cometary coma)
  envelope callable directly on 1D `(x,)`, 2D `(x, y)`, and 3D `(x, y, z)` coordinates
  around `center`:
  ```math
  n(\mathbf{x}) = n_0 \left(\frac{r_0}{\max(r, r_0)}\right)^{\text{power}}
  \exp\!\left(-\frac{\max(r - r_0, 0)}{H}\right).
  ```

````@example profiles_demo
using Exosphere

exp_p = ExponentialProfile(10.0, 1.0, 0.5)
pl_p = PowerLawProfile(10.0, 1.0, 2.0)
ch_p = ChamberlainProfile(10.0, 1.0, 2.0)
haser = Exosphere.HaserProfile(; n0 = 9.0, r0 = 1.0, H = Inf, power = 2.0)

println("Exponential: n(1.5) = ", round(neutral_density(exp_p, 1.5); sigdigits = 4),
    ", H = ", Exosphere.local_scale_height(exp_p, 1.5))
println("PowerLaw:    n(2.0) = ", neutral_density(pl_p, 2.0),
    ", H = ", Exosphere.local_scale_height(pl_p, 2.0))
println("Chamberlain: n(2.0) = ", round(neutral_density(ch_p, 2.0); sigdigits = 4),
    ", H = ", Exosphere.local_scale_height(ch_p, 2.0))
println("Haser 3D:    n(3,0,0) = ", haser(3.0, 0.0, 0.0))
````

## Multi-Component Exosphere Models

Each neutral component is described by a [`NeutralPopulation`](@ref) combining a density
profile, particle `mass`, bulk velocity model, and temperature model. [`ExosphereModel`](@ref)
combines one or more populations with a planetary radius and an EUV attenuation model, and is
queried via [`neutral_density`](@ref), [`neutral_state`](@ref), `Exosphere.local_scale_height`,
and [`photo_attenuation`](@ref).

## Cylindrical Shadow vs. Optical Depth & Chapman Attenuation

[`ExosphereModel`](@ref) supports geometric shadowing, analytic optical depth, or 3D ray
optical depth (mutually exclusive):

- **Geometric Shadow Cylinder ([`ShadowCylinder`](@ref))**: Points behind the planet
  ($\mathbf{x} \cdot \hat{\mathbf{s}} < 0$, downstream distance $\le \text{half\_height}$)
  within cylinder radius $R$ have `Exosphere.in_shadow == true` and
  `Exosphere.shadow_factor == 0.0`; all other points have attenuation `1.0`.
- **Plain Optical Depth ([`OpticalDepth`](@ref) with `chapman = false`)**: Computes vertical
  optical depth $\tau_v(r) = \sum_c n_c(r)\sigma_c H_c(r)$ on the dayside ($\tau = \max(\tau_v, \tau_{\text{floor}}) / \max(\cos\chi, \mu_{\text{floor}})$)
  and grazing-ray optical depth $\tau_g(p) = \sum_c n_c(p)\sigma_c \sqrt{2\pi p H_c(p)}$ at
  impact parameter $p = \sqrt{r^2 - (\mathbf{x}\cdot\hat{\mathbf{s}})^2} > R_p$ on the
  nightside.
- **Smith & Smith (1972) Chapman Function ([`OpticalDepth`](@ref) with `chapman = true`)**:
  Uses `Exosphere.chapman_function(Xp, cos_sza)` with $X_p = r / H_c$ for the dominant
  absorbing component (`chapman_component`, auto-selected by maximum $n_c(R_p)\sigma_c H_c$
  when unspecified) so that $\tau = \tau_v \operatorname{Ch}(X_p, \cos\chi)$ transitions
  smoothly across the terminator into the nightside shadow.
- **Line-of-Sight Ray Optical Depth ([`RayOpticalDepth`](@ref))**: Integrates column density
  numerically toward the Sun for asymmetric or gridded atmospheres.

````@example attenuation_demo
using Exosphere
using StaticArrays: SVector

sc = ShadowCylinder(; solar_dir = (1.0, 0.0, 0.0), radius = 1.0)
pop_o = NeutralPopulation(
    ExponentialProfile(100.0, 1.0, 0.2);
    mass = 16.0,
    temperature = 0.01,
)

od_plain = OpticalDepth(; cross_sections = (0.05,), solar_dir = (1.0, 0.0, 0.0), chapman = false)
od_chap = OpticalDepth(; cross_sections = (0.05,), solar_dir = (1.0, 0.0, 0.0), chapman = true)
exo_plain = ExosphereModel(pop_o; planet_radius = 1.0, optical_depth = od_plain, kB = 1.0)
exo_chap = ExosphereModel(pop_o; planet_radius = 1.0, optical_depth = od_chap, kB = 1.0)

x_day = SVector(1.5, 0.0, 0.0)
x_term = SVector(0.0, 1.5, 0.0)
x_night = SVector(-1.5, 0.5, 0.0)

for (label, x) in (("Dayside   ", x_day), ("Terminator", x_term), ("Nightside ", x_night))
    println(
        label,
        " | shadow = ", Exosphere.shadow_factor(sc, x),
        " | plain = ", round(photo_attenuation(exo_plain, x); sigdigits = 4),
        " | chapman = ", round(photo_attenuation(exo_chap, x); sigdigits = 4),
    )
end
````
