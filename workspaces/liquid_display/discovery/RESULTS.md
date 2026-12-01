# Phase III simulation results

Neither screened branch reached the first target of 16 independently controllable angular samples in a 15° field. These are model results at the existing electronics budget. The phase-separated textures produced optical contrast. The actuation transferred very little of that contrast into separately controllable angles.

| Angular samples | Grid | Samples per second at 60 Hz | Scan dwell | Distributed rank, held or sequential | Scan rank, existing glycerol rim |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 16 | 4 × 4 | 960 | 1,042 µs | 0 | 0 |
| 64 | 8 × 8 | 3,840 | 260 µs | 0 | 0 |
| 256 | 16 × 16 | 15,360 | 65.1 µs | 0 | 0 |
| 1,024 | 32 × 32 | 61,440 | 16.3 µs | 0 | 0 |
| 4,096 | 64 × 64 | 245,760 | 4.07 µs | 0 | 0 |

The branches have different screening thresholds. The distributed branch inherits a normalized noise assumption from the prior twin. The scan branch uses a signal-only floor of 100 photons per pupil bin and includes spot width and conjugate orders. Usable independently controllable image resolution is zero in both branches under those criteria.

## Distributed emission

The six model cards derive angular spectra from the composition and order fields. The model uses uniformly illuminated transmitted light, with separate accounting for the undiffracted pump. There is no assigned angular basis at the domain level and no simulated laser gain.

| 8 µm film, eight ports | Emergent domains per nominal texture | Median diameter | 16 × 16 relative rank | 60 Hz exposure, peak singular value | Approximate director relaxation groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cellulose tactoids | 31–37 | 5.1 µm | 2 | 4.7 × 10⁻¹² | 12–400 ms |
| Chromonic tactoids | 30–35 | 5.6 µm | 2 | 1.1 × 10⁻¹¹ | 4–127 ms |
| Chiral nematic | 20–25 | 5.4 µm | 2 | 1.8 × 10⁻¹¹ | 3–160 ms |
| Nematic resonators | 10–13 | 3.9 µm | 2 | 8.9 × 10⁻¹² | 3–264 ms |
| Graphene oxide | 0 | — | 1 | 2.8 × 10⁻¹³ | 158–160 ms |
| Magnetic colloid | 0–5 | 2.3 µm | 2 | 5.2 × 10⁻⁹ | 7–303 ms |

Relaxation group centers are for one local site per card. Singular values are fractional incident optical power per unit command. The absolute cutoff was approximately 1.07 × 10⁻³, after accounting for the 0.14 probe. The relative ranks omit that floor.

The electric drive produced approximately 144 V/m peak at the strongest modeled site. The strongest simulated 16 × 16 held operator across the co-design sweep was 1.2 × 10⁻⁸ for 12 µm magnetic colloid with the two-axis coil sensitivity. Its off-axis scattering proxy was about 19%. The strongest electrical operator was 3.1 × 10⁻¹¹ for the 8 µm chiral nematic with the four-port modeled drive. At nominal thickness, the most favorable 60 Hz sinusoidal response had peak singular value 1.6 × 10⁻⁹. Near-collinear angular maps and sub-floor modulation explain the near-unit relative reconstruction errors. At the same drive budget, eight slots raised the chiral card's relative rank to five at 16 × 16. Absolute rank stayed zero.

The cellulose and chromonic morphologies generally re-formed after the simulated wipe. Their calibrated angular response changed with the new texture. The magnetic lab scenario lost segmented domains under the chosen shear initialization. These tests indicate sensitivity to a change of initial conditions. Predicting physical recovery time requires measured post-wipe kinetics and a depth-dependent model.

The two LC droplet analogs produced segmented domains that could fit within the coating thickness by projected equivalent diameter. Spherical mode frequency and free spectral range are recorded for those cases as geometry estimates. The published high-Q and strongly coupled droplets are larger than the nominal film. Cavity loss, droplet contact, asphericity, excitation and outcoupling determine whether any fitted domain supports its estimated resonance.

The Rayleigh optical-binding screen put the single-dipole energy of 10–30 nm dielectric radii at approximately 7 × 10⁻¹² to 2 × 10⁻¹⁰ of thermal energy under the 15 W/m² uniform probe. This scale assumes an ordinary index contrast and no local resonant enhancement. A candidate relying on strong collective fields would need independent evidence of that enhancement.

## Scanned emission

At 3.84 kHz the glycerol model gives a deflection of 0.0000615°. At the 24 kHz FPGA DAC Nyquist frequency it gives 0.000384°. The nominal 3 mm illumination aperture has a first-order width of 0.009°. The bulk model gives roughly 880 MHz for 7.5° on one axis and a pressure e-folding distance of about 1 µm at that frequency. These two RF values extrapolate bulk low-frequency properties. The estimate excludes substrate-guided acoustic waves, which would need measured coupling to the liquid. Unlimited RF drive at the rim still produced zero detectable rank in this model.

The optimistic local-pressure launch in water produced detectable modes at all five target grids with ranks of 8, 32, 128, 422 and 250. Both conjugate orders had equal modeled power, leaving full-field arbitrary image resolution at zero. In the 16 × 16 water comparison the carrier sweep spanned approximately 32–482 MHz. Modeled acoustic access took 2.15–2.86 µs, per-pixel frame duty stayed below 0.374%, and mean on-target pupil power was 6.4 × 10⁻¹⁴ W. About 36% of collected image photons landed outside the requested pattern. At the brightest desired spot, an arbitrarily phased 8 ms exposure ranged from zero to 2.08 times its mean. Water and local pressure launch serve as comparison cases outside the currently modeled wipe-on frame.

A bulk-index acoustic wave and a free-surface height wave offer different mechanisms. The latter has a nominal inviscid capillary frequency of roughly 2.15 MHz at 7.5° in glycerol, but the modeled decay rate is hundreds of times the angular frequency. The weakly damped estimate is therefore outside its validity range. The published four-position LC result supplies a separate measured comparison. Its 170 ms observed transition is around 2,600 times the entire 16 × 16 scan slot at 60 Hz. [Four-position LC experiment](https://doi.org/10.1016/j.optlastec.2022.108623)

## Artifacts

`distributed.json` covers domain statistics, cross-talk, approximate frequency scales, rank, co-design and image fit. Each material NPZ contains six 2D textures, green static, held, lifted and sinusoidal excitation-to-retina operators, spectral angle maps, and reconstructions for all five target grids. Each material has a PNG overview and an SVG bench architecture.

`scan-summary.json`, `scan-operators.npz` and `scan-overview.png` cover both axes, both diffraction orders, existing and hypothetical hardware, brightness, timing and flicker. The scan architecture SVGs cover rim launch, local launch, the capillary mechanism and the liquid crystal comparator. `baselines.json` records the preserved Phase II results. `manifest.json` records source and artifact hashes.

See the [candidate formulations and validation roadmap](README.md) and the bench diagrams for [optical self-assembly](optical-binding.svg) and [coupled liquid resonators](coupled-resonators.svg).
