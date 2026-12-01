# Phase V · Writing transient optical structures

Run the module from the repository root. The input is the archived Phase IV power operator. Supply another Phase IV run with `--baseline PATH`.

```sh
python3 -m workspaces.liquid_display.writing.run
```

## What can be written

The supplied oro.svg connects two phase/frequency excitations to a transient index structure. A realizable optical version superposes coherent fields. The material responds to intensity, so the grating vector is the difference of the two incident wavevectors. Changing their relative phase translates fringes. Changing amplitude changes diffraction depth. Steering the diffracted beam requires changing the launch direction or selecting another physical beam pair. Merely altering the electrical phase of a fixed pair cannot rotate the grating.

| Formulation or mechanism | Measurement and implication |
|---|---|
| Anthraquinone dye in a nematic liquid | A planar LC specimen with DC bias recorded and erased two-beam gratings in about 1 ms and reached up to 20% diffraction efficiency at 632.8 nm. These are cell measurements. The open film needs its own field and anchoring characterization. [Experiment](https://doi.org/10.1088/0963-9659/5/6/006) |
| ZnS/InP quantum-dot-doped nematic | Recorded periods of 1.4 and 2.2 µm correspond to 714 and 455 cycles/mm. The authors measured 6.7 ms buildup at 27 V and up to 30% diffraction efficiency under their tested conditions. Higher bias compromised efficiency. Their image demonstration used a 488 nm reference and an SLM-patterned object beam at 30 and 20 mW respectively. Those images are an external optical-writing positive control. [Primary measurements, Figs. 7–10](https://sdl.sjtu.edu.cn/uploadfiles/2016/06/20160622171900190.pdf) |
| Dye-doped LC electrical writing and electrohydrodynamic instability | A patterned-electrode LC grating had a 283 ms rise at 5 V. Electroconvection also distorted a nematic–isotropic interface periodically. Natural roll spacing could supply a carrier, but controlled orientation, phase and nucleation under lateral rim drive remain unmeasured. A lateral electrical Fourier harmonic of period 10 µm decays by exp(−2πd/10 µm) away from a planar boundary. Even d = 1 mm suppresses direct high-frequency writing. Stop before assigning pixel controls to rolls. [Electrical grating](https://www.mdpi.com/2073-4360/11/6/1051) · [Electroconvection](https://doi.org/10.1103/PhysRevE.54.5227) |
| Dielectrophoretic assembly and field-induced photonic crystals | Coplanar AC electrodes organized microspheres into diffracting hexagonal crystals with one axis along the field. Magnetite clusters have shown reversible field-tuned color. Both are candidates for common tuning. Individual lattice sites or Fourier components have no demonstrated rim controls. [Electric assembly](https://doi.org/10.1021/la035812y) · [Magnetic assembly](https://doi.org/10.1002/anie.200701992) |
| Optical gradient forces and nonlinear wave mixing | Four-wave mixing in 234 nm latex spheres yielded an effective nonlinear index of 3.6 × 10⁻¹³ m²/W. At 15 W/m² the transferred index scale is 5.4 × 10⁻¹². Across 8 µm at 532 nm the phase is roughly 5 × 10⁻¹⁰ rad. Even granting full fringe visibility, weak first-order efficiency is about 7 × 10⁻²⁰. Uniform illumination also lacks a lateral intensity gradient. Stop at the power bound. [Four-wave mixing experiment](https://doi.org/10.1364/OL.6.000284) |

## Forward calculation and hardware limits

The optical comparison uses up to three fixed 488 nm plane waves, independently gated with the existing FPGA amplitude quantizer. Constant summed launch power produces 78.1 and 117.2 cycles/mm on orthogonal axes and a third vector equal to their difference. The three fringe phases have two independent differences. A single beam gives exactly zero spatial modulation. The three fundamental probe deflections are approximately 2.38°, 3.58° and 4.30°. Higher orders arise from the exponential phase transmission. The writer launches spatially patterned **interference** even if the individual beams are uniform. Selecting those fringes through computer commands could violate the projector-free requirement. This branch is a conditional comparison. An SLM/object-image writer is outside the allowed architecture.

A local first-order relaxation integrates the intensity-dependent refractive response for every pixel during writing and erasure. A uniformly illuminated 532 nm thin screen diffracts the probe. Fourier power is mapped into angular bins with acceptance from a shifted 3 mm aperture 14 mm from the film. The periodic texture approximates many repeated cells under the aperture. It omits edge diffraction, prescription aberrations, scattering and DC glare. Domains, fringe orientation and optical output lobes are never optimized. An assumed effective Δn of 0.005 per unit intensity contrast and equal 6.7 ms writing and erasure time constants illustrate the consequences of transferring a cell response. Actual open-film Δn, incident writing irradiance required for this gain, transport roll-off and erase time remain unknown. A 10–90% experimental rise time may differ from a first-order time constant.

The run retains single-pair maps, simultaneous three-beam mixing, sequential inverse fits and post-write decay. The sequential schedule is initialized by nonnegative least squares over single-pair exposures and propagated with memory across slots. Quantized timing and finite buildup limit switching. At 60 Hz a 256-sample raster has only 65 µs per point, roughly 1% of the assumed relaxation time. The model reconstructs sparse angular features at infinity focus. The fixed plane-wave differences supply no freely controllable quadratic phase for depth focusing. It does not establish a focused arbitrary virtual image. The probe is uniform and coherent. To retain 90% average fringe visibility with Gaussian phase jitter, differential path RMS must stay below 36 nm at 488 nm. The source coherence length must exceed the beam path mismatch.

Film thickness alone at 6, 8 and 10 µm gave peak bins of 0.90, 1.58 and 2.42 µW for the conditional pair. These are synthetic thickness perturbations. Repeatability after actual independent wipes remains unknown. Writing-light absorption, photobleaching, convection, surface slope and drift can change both the generated grating and its registered phase. At the published display's 50 mW combined writing power, heat deposited in the illuminated specimen is bounded by 50 mW times the absorbed fraction, plus any electrical dissipation. A temperature prediction needs absorption, footprint and thermal impedance.

## Contrast and substrate-guided acoustics

The 16 × 16 grid spans 15°. Background flux per bin is scene luminance times pupil area and bin solid angle divided by green luminous efficacy. The screen assumes a green-equivalent scene, 3 mm pupil, 60 Hz exposure, 20% effective photon conversion, and paired reference/signal shot noise. Take the larger of a five-sigma shot threshold and a Weber increment. The data include contrasts of 1%, 5% and 20%. These are design sensitivities. Human contrast threshold depends on adaptation, stimulus size, duration and fixation. DC leakage, haze, eye motion, field nonuniformity and low-light spectral response require measurement. [Blackwell contrast measurements](https://doi.org/10.1364/JOSA.36.000624)

| Scene cd/m² | 5% design floor, nW/bin | Required power gain over Phase IV at 1% acoustic delivery |
|---:|---:|---:|
| 0.1 | 0.0000433 | 0.0021 |
| 10 | 0.00157 | 0.074 |
| 100 | 0.0157 | 0.74 |
| 1,000 | 0.157 | 7.4 |
| 10,000 | 1.57 | 74 |

The prior 2.4-fold deficit compared total pupil power with a per-bin floor. The favorable peak bin is 2.11 nW at perfect delivery and 0.0211 nW at 1%. Against 20.25 nW these require approximately 9.6× and 961× power gain. Against the revised 100 cd/m², 5% floor the latter clears threshold without resonance. This is peak full-dwell signal. Short dwell, symmetric conjugates and sparse axes reduce usable image content.

As a conditional resonance test, acoustic energy buildup at equal delivered power scales approximately with energy lifetime divided by aperture transit time (0.91 µs). A 7.4-fold gain at 100 MHz requires Q around 4,200 and a linewidth around 24 kHz. At 74-fold gain these become Q around 42,000 and 2.4 kHz. These are requirements on a loaded, wetted lens with removable contact. There is no measured device Q here to credit either gain. A single such resonance covers a narrow slice of the hundreds-of-MHz steering band, and the real grating still makes paired orders. The original full-field image conclusion survives the revised single-spot detectability result.

## Bench validation

1. On three independently wiped ordinary-lens coupons, compare carrier-only, dye–nematic and QD–nematic specimens against a published-style biased cell. Log open-film thickness, temperature, mass, bias orientation and transmission.
2. With a uniform probe, measure write-on and write-off first-order power, vector, linewidth and phase while sweeping the relative phase of two fixed optical inputs. Compare one beam, mutually incoherent beams and overlapping coherent beams at equal absorbed power. Keep patterned optical writing labeled throughout.
3. On bare and freshly coated lenses, measure removable-contact insertion loss, loaded Q, spatial displacement and wet-versus-dry optical response at each RF carrier. Collect each diffraction order independently behind the same pupil.
4. Repeat calibration on held-out wipes, then test an asymmetric image at several focal distances, pupil positions and scene luminances. Record absolute per-bin power, veiling luminance and temporal contrast. Advance only if held-out target pixels are independently reproducible.
