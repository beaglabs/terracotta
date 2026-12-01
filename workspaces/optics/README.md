# Ceiling projection with addressed shutters

This retrofit experiment uses one ceiling emitter to alternate between two different 532 nm holograms. Both viewers use the same modeled grating. Each lens has a neutral orientation calibrated to its reference seat. The [experiment card](../../experiments/ceiling-hybrid.json) defines ceiling and viewer geometry, beam widths at the receiver plane, pupil size, and assumed timing and shutter transmission.

```sh
python3 twin.py flat-grating
python3 twin.py ceiling-hybrid --response build/experiments/retrofit-film/FLAT_GRATING_RUN
```

Use the directory printed by the first command for the second command. Use the optics workspace requirements for this experiment. An existing environment with NumPy, SciPy, and Matplotlib also suffices.

At nominal poses, the model compares a separate aim point for each frame with a single broad aim shared by both viewers. For each beam mode it computes the intended and unintended power passing each pupil with the shutter disabled and enabled. The shutter uses assumed perfect address decoding, open and closed transmission, and a configured switching guard. Power is normalized to average emitter power across alternating frames. The detector images reuse the scalar Fourier model for ideal phase-encoded arrows and sum their intensities with those power weights.

The separate position and pitch sweep assumes ideal steering toward the intended viewer. It uses the supplied flat-film response for angular efficiency, the grating direction for pupil displacement, and a Gaussian beam integral for pupil capture. Blank cells indicate incidence outside the characterized angular range. The model covers one vertical plane and one pupil per viewer. Lens curvature, pose-tracking errors, room reflections, real projector optics, and measured shutter and addressing behavior remain outside this model.

The CLI writes detector images and phase masks, a pose sweep, a summary of the four configurations, a plot, and a manifest with hashes of the upstream flat-grating outputs.

## Curved prescription-lens wavefront simulation

The [curved lens card](../../experiments/curved-bayfol.json) defines an assumed 80 mm spherical front radius, a −2.00 D prescription, a 14 mm lens-to-pupil distance, and a 3 mm pupil. The solver computes the local incidence angle and the optical path of a conformally wrapped grating. It interpolates the complex first-order response from the S4 workspace and applies a thin-lens prescription phase. SciPy angular-spectrum propagation carries the field to the pupil, and the artificial eye focuses the pupil field onto a retinal plane.

```sh
python3 twin.py curved-bayfol --response build/experiments/retrofit-film/FLAT_GRATING_RUN --cross-check-hcipy
```

With HCIPy installed, the flag independently evaluates retinal intensity using HCIPy's Fraunhofer propagator and compares normalized intensities for every case. The SciPy solver also runs without the flag. The output shows a flat plano control, a flat prescription, a curved prescription, and the curved prescription with ideal phase-only projector compensation. Power is referenced to the modeled illuminated launch field. The phase correction is calculated from the modeled film and lens for a single fixed pose.

This is a scalar local-plane model at one wavelength and polarization. It uses a thin-lens prescription phase in place of sequential front- and back-surface refraction. Film strain, adhesive layers, mount-induced distortion, and other diffraction orders remain future model inputs. The exported values are simulated.

## Synthetic colloidal silica opal

Run `python3 twin.py silica-opal` using a Python environment with NumPy. The [candidate card](../../experiments/synthetic-silica-opal.json) records monodisperse silica spheres in a liquid suspension and an assumed dried close-packed FCC structure with (111) planes parallel to a flat lens. The optical model uses a through-thickness average of the sphere cross sections, fused-silica dispersion, and a TE transfer matrix with a homogeneous lens half-space. It compares air-filled pores against liquid-filled pores in an already formed opal.

The screen reports the Bragg reflection band, specular reflectance, and forward power crossing into the lens. The planar average omits lateral diffraction, haze, defects, and the formation dynamics of the coating. A three-dimensional optical model is needed to assess a lattice or patterned domain that steers light toward the pupil. The size and orientation distributions, local porosity, and dry thickness are material inputs to measure or estimate with a separate deposition or self-assembly model.

## Seven-family liquid coating screen

Run `python3 twin.py liquid-screen` with NumPy, SciPy and Matplotlib installed. The [screening card](../../experiments/liquid-coating-screen.json) records the parameter ranges, geometry and source links. Each run writes a JSON summary, screening plot, angular traces, and raw sensitivity data for each model. The coupon simulations use a flat front interface with a homogeneous lens half-space. The projector steering cases share 532 nm, 30° incidence in air, and a normal target ray in the model lens. The Bayfol reference uses its original TAC-backed air-exit stack.

| Candidate | Model | Main quantities |
| --- | --- | --- |
| Colloidal silica photonic crystal | Axial transfer matrix for an ideal dried FCC opal | Bragg peak and reflection spectrum, with and without pore filling |
| Liquid crystalline polymer | Thin geometric-phase polarization grating | Designed-order power for s and matched circular input |
| Quantum-dot ink | Absorption, photon yield, Stokes energy ratio, and projected pupil solid angle | Conversion and geometric collection for a separate 450 nm pump |
| Sol-gel nanocomposite | Uniform thin film plus TE RCWA for a sinusoidal index pattern | Forward transmission, first-order efficiency, and exit-angle shift under assumed lateral shrinkage |
| Holographic photopolymer | TE RCWA for a slanted volume grating | First-order efficiency versus angle, thickness and recorded index modulation |
| Photoresponsive polymer | Scalar sinusoidal phase relief with first-order write and decay | First-order efficiency and retention versus assumed kinetics |
| Dielectric nanoparticle ink | TE RCWA of a binary grating retained from a template | First-order efficiency versus ridge height, index and fill fraction |

Angular curves show power in the designed diffraction order as the incidence varies. The output angle of that order can move with incidence. A null bandwidth means the sweep did not bracket both half-power crossings. The RCWA families check lossless energy accounting and compare the strongest nominal variant at two numerical resolutions. The thin polarization and relief models are approximations. The listed steering numbers are fractions at the coating output, before pupil clipping and retinal formation.

This is a first-pass parameter screen. The card distinguishes sourced silica inputs from illustrative process and optical ranges. It assumes the dried, recorded, or templated structures exist. Drying and assembly, diffuse haze, durability, and coupon-level visible transmission across the full spectral range are open. The QD case reports collected fluorescence rather than projected image power. The opal case reports axial reflection and transmission. No measured product-performance claims follow from these runs.

### Opal mixture and transmission sweep

Run `python3 twin.py opal-mixture`. The [mixture card](../../experiments/opal-mixture.json) compares 230, 250, and 280 nm spheres at four wet solids loadings and three assumed pore water fractions. For each loading the volume balance assumes a 40 µm wet film, complete silica retention, and ideal FCC packing. The optical model truncates the periodic profile at the estimated dry thickness. It adds an incoherent, uncoated rear lens interface to the existing TE transfer matrix and sweeps 380–780 nm at normal incidence for see-through and at 30° for projection.

The report records spectral means, minima and coarse color-band differences. These are spectral transmission metrics with equal wavelength weighting. The ranking maximizes the smaller of the minimum see-through transmission anywhere in the visible band and the minimum 532 nm projector transmission across pore states. It addresses transmission only. Opal formation, disorder, haze, adhesion, and steering into a selected image order require additional models or measurements.

### Liquid photopolymer with dispersed silica

Run `python3 twin.py photopolymer-blends`. The [blend card](../../experiments/photopolymer-blends.json) compares a plain polymer scenario with three loadings of 13 nm dispersed silica. It takes thickness shrinkage for the loaded cases from published methacrylate coupons and uses an illustrative 8% shrinkage for the plain case. The simulations represent a family of scenarios because the literature coating and current eyeglass coating have different geometries and may use different binders. Index modulation is an independent sensitivity variable.

The film is pinned on a flat rigid coupon. Thickness shrinkage compresses the axial grating component and leaves the lateral pitch fixed. The comparison includes recording the nominal slant directly and precompensating the written slant for expected shrinkage. The TE Fourier-modal solver returns power in the designed order into the lens at 532 nm. The incidence curve can be used to compare efficiency and angular detuning, while pupil capture still depends on the direction of the outgoing ray.

The clarity estimate covers a uniform index-mixed coating with an incoherent rear lens surface and isolated-particle Rayleigh scattering. Coherent grating response and measured haze, aggregation, clarity after cure, and adhesion are separate questions. Outputs include the matched 24 µm comparison, a thickness and modulation sweep, and the best modeled minimum order power in the specified ±2° incidence window for each formulation.

### Green pupil-expansion and field-of-view screen

Run `python3 twin.py pupil-expansion`. The [experiment card](../../experiments/pupil-expansion.json) sets a 32° diagonal field over a 16 × 18 mm eyebox at 15 mm eye relief. A 3 mm pupil is translated across a sampled grid. A position passes only when every sampled field point reaches 1% of power incident on the coating and the worst field point retains at least 50% of the brightest field point at that position. These are engineering thresholds for the numerical screen.

A two-wave detuning model evaluates the projected field directions and grating acceptance. The nominal plain-photopolymer case is checked against TE RCWA. The model traces each field through the finite clear aperture and integrates Gaussian exit-pupil footprints over the moving pupil. It compares one pupil, nine equal-power pupils, a thinner recording, and three angle zones with equal power allocated per zone. A separate diagnostic uses seven angle zones and assumes lossless routing of each field point to its strongest zone. Routing hardware and how the coating makes the pupil replicas remain open.

Outputs contain the worst-field pupil power maps, angular response, field-of-view sweeps, and a denser field-grid check at the target. Replicas add as intensities. The geometric pupil-overlap metric flags where more than one copy contributes power. Coherent artifacts, image sharpness, broadband color, and performance on a real lens need additional models.

### Fixed-budget pupil power allocation

Run `python3 twin.py pupil-rebalance` to compare equal power with a max-min allocation for the same nine pupil locations, footprints, 32° field, and ideal lossless routing case. A linear program maximizes the weakest field-point power over the entire target box under a unit sum of nonnegative replica powers. The verification grid uses 0.125 mm spacing and a 61 × 61 field grid. The result reports both the weakest position and the fraction meeting the power and uniformity thresholds. A better weakest point can come at the cost of fewer points passing the floor.

This calculation assumes controlled relative powers and ideal routing. It keeps the position, width, grating response and total power fixed. The plot's white contours mark the 1% cutoff.
