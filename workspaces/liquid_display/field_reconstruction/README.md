# Phase XXI | Spatial fields formed by the wipe

The commercial target is a registered visible distribution of navigation and multispectral information. An exposed, permanently liquid wipe must generate or route that distribution on an ordinary unmodified lens. No prescribed graphic vocabulary is needed. All physical work below is restricted to unworn coupons.

## Control architecture

```mermaid
flowchart LR
 Sensors[Time-stamped measurements and shared anchors] --> Estimate[Local pose, bearing and uncertainty]
 Estimate --> Control[Desired angular intensity and writer commands]
 Control --> Writer[Removable coherent writer ports]
 Writer --> Liquid[Exposed liquid index modulation]
 Read[Fixed non-image-bearing visible read beam] --> Liquid
 Liquid --> Field[Diffracted visible angular field]
 Field --> Camera[Pupil and angular camera]
 Camera --> Control
```

**Patterned writing is conditional and requires explicit acceptance before adopting this architecture.** Only the calculated comparison uses it here. The frame supplies excitation and a fixed read wave; removing the phase response mathematically returns the entire field to the undiffracted order outside the viewing window. Uniformly excited directional or collective emitters remain primary-compatible if their wavevector can be independently controlled by removable fields. An emitter population with a single fixed output pattern cannot produce this progression under one scalar linear drive.

## Forward model and scope

Run python3 -m workspaces.liquid_display.field_reconstruction.run from repository root (NumPy, SciPy and Matplotlib). The Fourier cell spans twenty central grating periods; each Fourier increment changes transverse direction cosine by sin(20°)/20, about 0.98° near normal. The 7×7 observation window samples angular orders. For each read color the carrier lattice is rescaled to co-register those angles. Ideal longitudinal phase matching, periodic lateral illumination and independent time slots for colors are favorable assumptions. Finite pupil, aberrations, curved lens geometry, haze and writer wavelength leakage are not fitted. The point result is integrated power in one order; the one-degree filled reference dot sets the power target. The model does not certify a one-degree spot profile.

For simultaneous writing, one coherent reference interferes with **all** sidebands. Their squared field includes sideband-to-sideband beats. The fixed writer power splits equally between reference and combined sidebands. Assume index proportional to the AC intensity, clipped at ±1.0214×10⁻⁴, with aligned input phases. Propagate exp(i2πhΔn/λ) and extract angular powers. Clipping is an assumed constitutive law, not measured. Internal checks verify energy conservation and reproduce the Phase XX single-order Bessel solution. Sequential steering assigns fractional dwell proportional to requested intensity; no transition or blanking losses are charged. Normalized error uses absolute requested power, so uniform dimming counts as failure. RGB panels show relative optical channel powers, not calibrated color appearance. They are spatial field reconstructions, not retinal recordings.

At 546 nm, 135 µW read power and assumed 25% collection, the stationary order carries 0.746 nW. Three steering commands translate the order on the angular grid. Two equal simultaneous requests deliver 0.265 nW peak; removing the second request changes the remaining point to 0.746 nW. Sequential equal dwell gives 0.373 nW each. Neither is independent constant-brightness control. The gradient, extended regions and multispectral overlay test 42, 21 and 147 nonzero channel-angle slots. At 10 frames/s the overlay has only 0.68 ms average time per sequential slot; weak bins get still less. The 15 ms amplitude decay assumed in Phase XX precludes clean switching at that rate without active erase or a different material. Simultaneous operation avoids per-angle dwell but needs many calibrated complex inputs, cross-beat suppression and material dynamic range. Alternative phases and nonlinear response laws could change the numerical loss. No measured extended collective liquid mode offers independent field coefficients to substitute here.

## Measurement meaning and registration

The example uses a single synthetic geographic waypoint and two local poses. A short-range tangent-plane transform yields each bearing; 0.25 m lateral relative uncertainty and 0.3° heading uncertainty propagate into the target width. The chart approximates one degree per grid step. A changing pose would additionally require timestamp alignment and recalibration. Four synthetic RF stations provide occupied-bin fractions; Gaussian interpolation estimates coverage between them. Distance-based support attenuates poorly sampled locations and is a heuristic, not a statistical confidence interval. RF coverage is a computed representation of receiver measurements. IR intensity and range are synthetic co-registered observations with assumed normalized σ=0.05 and range σ=0.25 m, saved alongside the fields. Red carries IR, green carries support-weighted RF, and blue encodes inverse range linearly as 1−depth/12. These colors are an encoding, not observed scene color. The common known-range registration is a simplification; real shared maps require extrinsics, valid depth, covariance and occlusion handling.

## Material decision at the required spatial frequency

|Lead|Experimental evidence|Gap at the operating point|
|---|---|---|
|Azo-doped LC|A transient grating threshold near 0.15 mJ/cm² under 4 ns, 355 nm excitation; a separate biased cell reported 20% diffraction.|The threshold dose takes 1.59 ms at 943 W/m², but peak intensity, anchoring and temporal response differ. Neither result demonstrates the required index amplitude on exposed glass. [Transient experiment](https://www.nature.com/articles/s41598-019-42140-x.pdf) · [Biased cell](https://doi.org/10.1088/0963-9659/5/6/006)|
|Photochromic memory|A fabricated diarylethene-clad ring showed order 0.02 material index change in the telecom band.|Need the visible, reversible spatial Fourier coefficient after writing and the erase time in a freely wiped dispersion. Long retention alone obstructs rewriting. [Experiment](https://doi.org/10.1364/OPTICA.529336)|
|Colloidal quantum wells|Phase and transient absorption measured by ultrafast pump–probe in solution.|[Phase XIV](../continuous/README.md) favorable population model gives only ~5×10⁻⁸ ensemble index swing at its assumed CW drive. Directional spontaneous emission supplies neither a narrow steerable field nor a coherent aperture. [Phase measurement](https://doi.org/10.1021/acs.nanolett.1c03181)|
|Thermal, Kerr and resonant scattering|Measured Kerr coefficient ~5×10⁻¹⁸ m²/W in the reference liquid; supported Si scattering changes under intense localized excitation.|Kerr response at 943 W/m² is ~4.7×10⁻¹⁵. Thermal diffusion suppresses micron-period gratings; a scattering-intensity change supplies no measured phase coefficient for a wipe. [Phase XIV numerical and experimental comparison](../continuous/README.md)|

For the Si reference the reported irradiance is 1.3–6 mW/µm² (1,300–6,000 W/mm²). No candidate has simultaneous measured dose, complex index, acceptance, switching, transmission, haze and independent-wipe statistics at the design point. Where evidence is missing the simulation assigns no measured material performance.

## Discovery specification and coupon gates

1. At 546 nm in an 8 µm exposed liquid film, measure the **reversible complex index Fourier amplitude** versus calibrated writer dose and delay. Required peak sinusoidal real amplitude ~1.02×10⁻⁴ gives ~2.21×10⁻⁵ matched first-order efficiency before collection. Start at 1.596 µm period, then sweep 1.385–1.885 µm and both transverse axes. Measure phase separately from absorptive modulation and fluorescence.
2. On at least five independent wipes per formulation randomize dry, read only, write only, both, removed and reapplied states. Image both near pupil and angular distributions; measure centroid, parasitic orders, aperture uniformity, decay and erase. Require ≥90% loss of commanded excess power on removal. Verify persistent liquidity, >85% visible transmission and <3% haze on the same ordinary lens.
3. Sweep excitation irradiance, pulse duration and duty separately. At 943 W/m² and 15% absorption a 1 cm² patch absorbs 14.1 mW; over 10 ms the incident dose is 0.943 mJ/cm². Record actual absorption, thermal transients and accessible spectral radiance; no wearer exposure limit or thermal clearance follows from this calculation.
4. Only after the single-point gate, hold one requested bearing fixed while varying a second through zero to full power. Record the entire spectrum, small-signal cross-response and hysteresis; compare sequential and simultaneous operation at equal average drive. Sweep wavelength and delay before color fields. Validate sampled coverage and uncertainty against held-out sensor observations independently of optical reconstruction.

The immediate material discovery remains a dose-efficient, low-loss, reversibly writable **micron-period index contrast on the open lens**. Sequential extended fields also require faster erasure; simultaneous fields require measured multiplex dynamic range and selectivity. A scalar bulk index measurement cannot resolve those questions.
