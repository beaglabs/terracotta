# Phase XXII | Useful light per controlled direction

Retain a permanently liquid exposed wipe on ordinary unmodified glass. Uniform pumping of internal emitters is the primary branch. All spatial writing below is conditional, including an emissive guide if its extraction grating must be optically written. Removing the wipe must disable the commanded field. Here “amplification” means improved conversion or routing efficiency; neither model contains optical gain.

## A. Reversible optical path modulation

At 546 nm, 8 µm depth, 135 µW read and 25% pupil collection, one matched sinusoid delivers 33.75 µW × J₁(2πhΔn/λ)². Increasing sinusoidal *amplitude* from 10⁻⁴ to 10⁻³ gives 0.715 to 71.36 nW, and 10⁻² gives 5.76 µW. The model assumes uniform depth, no absorption and ideal matching; a volume grating requires thickness/detuning measurements. At 10⁻³ the required optical-path amplitude is 8 nm at 626 cycles/mm. A whole-film phase shift does not qualify.

|Mechanism|Evidence and discriminating measurement|
|---|---|
|Nematic birefringence and cooperative reorientation|Photoresponsive LC transient-grating imaging measured pulsed phase evolution and flow-coupled orientation, using 4 ns UV excitation. A bulk birefringence of 0.1 as an illustrative scale needs only 1% spatial variation in effective projection for 10⁻³. Elastic smoothing, initial alignment, domain tilt and anchoring determine whether a micron-period Fourier component survives. Measure polarization-resolved phase versus spatial frequency and dose; do not infer contrast from intrinsic birefringence. [Transient experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC6453968/)|
|Reversible photochemistry|A diarylethene-clad fabricated ring showed a telecom index change of order 0.02. Even granting that endpoint, ~5% sinusoidal conversion amplitude would be required at full loading and overlap, before dilution and visible dispersion. Measure visible differential index and absorption, dark diffusion and optical erase. [Ring experiment](https://doi.org/10.1364/OPTICA.529336)|
|Dielectric resonance|Single supported silicon resonators show optically induced scattering changes at high local irradiance. Forward phase, absorption, particle loading and angular haze must be measured together. Neither a scattering enhancement nor an isolated resonance shift establishes a usable ensemble index swing. [Experiment](https://doi.org/10.1038/s41467-020-17846-6)|
|Bulk plus interface|Transmitted optical path approximately hδn+(n−1)δh at normal incidence. With n=1.5 a 16 nm sinusoidal free-surface displacement alone equals the 8 nm target. Correlated bulk and surface changes can add or cancel. Free-surface grating experiments establish the principle at longer periods. Measure surface profile simultaneously with transmission phase and subtract dry substrate vibration. [Experiment](https://doi.org/10.1088/0957-0233/17/6/037)|

No cited experiment demonstrates the requested amplitude, period, bandwidth and transparency simultaneously after independent exposed wipes. At the inherited 943 W/m² a 1 ms write supplies 0.0943 mJ/cm²; equal fluence to a short pulse cannot establish equal response. Test under the intended drive waveform.

## B. Uniformly pumped QD/CQW routing

Use the earlier illustrative green budget of 0.839 mW emitted (9 mm², 15% absorption, 80% photon yield, 450→546 nm). This is a reference for both emitter classes; comparable quantum yield or spectrum in a particular CQW wipe requires measurement. A subset of independent emission events can feed the same guided mode. Their powers add. Momentum-selective extraction of those modes can narrow angular output without mutual coherence between emitters. Direct free-space fluorescence adds a diffuse veil. A population sharing one guide and a uniform pump still needs a selectable coupling coefficient for each commanded direction.

For a 2 mm path the per-route ceiling is Pemit β exp(−2 mm/L) ε f/N, with guided fraction β, power attenuation length L, desired-order extraction ε, pupil collection f and equal allocation to N routes. For β=1%, L=2 mm, ε=1%, f=25%, useful power totals 7.72 nW, or 0.158 nW each over 49 routes. None of those coupling parameters has been measured for a qualifying film. At 49 × 0.746 nW the required product β exp(−d/L) ε is ≥1.74×10⁻⁴ for that collection. Increasing ε depletes a shared guide and can change every downstream channel. The hybrid CSV sweeps the factors; equal splitting is an energy ceiling, not evidence of independent control.

Patterned QD thin films and electron-beam-patterned QD hydrogel gratings demonstrate selective extraction but rely on fabricated geometry. A liquid guide also needs confinement against the lens, low reabsorption and a persistent output aperture. CQW dipole alignment may raise coupling to one polarization; a resonator can select a narrower spectrum at a cost in collected bandwidth. Measure guided fraction and polarization branching separately from the outcoupler. [Thin-film experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC5389735/) · [Hydrogel experiment](https://www.nature.com/articles/s41467-024-45284-1)

For first-order guided output sinθ = n_eff−λ/Λ. Near normal, n_eff≈1.5 at 546 nm requires Λ≈364 nm, **not the 1.596 µm free-space carrier**. With negligible effective-index dispersion, a 10 nm emission width then spreads roughly 1.57°, or ~6.4 nm bandwidth for a 1° spread. Multiple guided indices add angular cross-talk. Measure angle × wavelength maps and integrate only the intended pupil, band and angular bin. The narrowest spectral filter may improve purity while reducing useful watts.

## C. Control and update limits

|Scheme at equal total optical power|Useful power, cross-talk and cadence|
|---|---|
|Common coherent writer|The Phase XXI saturation law includes sideband interference. At Δn=10⁻³ a pair gives 25.33 nW each; requesting the second reduces the unchanged port by 64.5%. Other dark bins inside this seven-degree window contain 0.80% of lit-bin power. These are different kinds of cross-talk. Increasing Δn improves power but hardly changes the first ratio. A jointly written field can update without N serial writes; with 15 ms first-order dynamics 90% settling takes 34.5 ms (~29 updates/s ceiling).|
|Wavelength channels|Two independently selective gratings sharing equal green-equivalent read power could each get 35.68 nW at 10⁻³; three get 23.79 nW, before filters. For Lorentzian power acceptance, separation ≥4.98 FWHM gives ≤1% adjacent-channel leakage. Spectral branching must exist in the liquid; RGB addressing also changes wavelength and angle calibration. Parallel updates retain the actuator bandwidth.|
|Polarization|Two orthogonal channels at best, 35.68 nW each at equal sharing before polarization loss; 20 dB extinction corresponds to 1% leakage. Rotational disorder, depolarization and the need for independently driven responses can erase this advantage. No arbitrary N-way basis follows.|
|Separate domains|N equal-area independently controlled regions at fixed irradiance give at most 71.36/N nW per green region under identical collection. Beam spill and guide coupling determine leakage. A square subdivision reduces aperture width by √N, broadening its diffraction lobe by √N and potentially missing the pupil. Local addressing or spatial writing is conditional. Parallel field update requires separate actuators.|
|Sequential steering|For exponential 15 ms amplitude decay, blank 34.54 ms to reach 1% old-order power. Remaining duty = max(0,1−N f_frame t_blank). Eight equal green samples at 2 Hz retain 44.7% duty, ~3.99 nW each; maximum frame rates even with zero dwell are 3.62 Hz for eight and 0.197 Hz for 147. For 147 at 10 Hz and ≥50% duty, τ must be ≤0.148 ms. Actual buildup, read synchronization and active erase affect these limits.|

## Fields and perceptual gates

The CPU comparison preserves the Phase XXI fixed-power writer, 7×7 angular lattice and calibrated single-order check. It compares the previous clipping law, the same law with 10⁻³ peak response, and sequential operation with blanking at 10 Hz. All simultaneous colors use separate time slots without settling loss, a favorable bound. Plots use one target power scale; one global attenuation may reduce excessive brightness, never increase it. CSV reports raw in-window watts and error after attenuation. Window power includes wrong-bin light. The combined field requests 24.93 nW summed over channels and angles; the stronger writer delivers 6.21 nW inside the window with relative error 0.773. Green-equivalent power is a common engineering scale; RGB appearance requires wavelength-dependent photometry.

Synthetic IR and range observations, RF occupancy samples and their interpolation support come from Phase XXI. The RF field is an inferred spatial estimate of occupied-bin fractions, not direct observation of radio waves. Two test waypoint bearings have 0.78° Gaussian uncertainty each. Their reconstructed intensities can overlap. Depth contours encode proximity to the 8 m isorange, with 0.35 m width; prior range noise is 0.25 m. No extra angular resolution can remove measurement uncertainty.

Define provisional task minima from half the smallest feature width, and test contrast by forced choice on recorded fields. The following are design/test values, not population psychophysical thresholds. Added Weber contrast is relative to transmitted ambient; the green 1° reference uses 0.746 nW for 30% at 1,000 cd/m².

|Task and decision|Provisional angular pitch and contrast to test|
|---|---|
|IR, identify warmer side of ~3° feature|≤1.5°, 5–15% added contrast|
|RF, locate higher-support coverage patch ≥4° wide|≤2°, 10–20%; mask low-support differences|
|Depth, locate 1° wide boundary|≤0.5°, 15–30%; the 1° lattice undersamples this case|
|Separate waypoint bearings ~3° apart with 0.78° uncertainty|≤1°, 15–30%; score localization error against uncertainty|
|Combined color gradients, identify both modality and side|≤1° for ≥2° features, 10–30% luminance contrast plus separately measured chromatic discrimination|

Estimate actual minima by fitting task accuracy against contrast and sampling at each ambient; report the 75%-correct point for balanced two-choice decisions and its confidence interval. Mask uncertain sensor regions and compare against original co-registered measurements. Blinded evaluations use calibrated coupon-camera replays only.

## Unworn coupon decision sequence

1. On ordinary stock lenses, compare dry, read only, uniform pump only, both, removed and rewiped conditions. No cure, cover, permanent pattern or cell. Record spatial thickness, absorbed pump dose, emitted spectrum, temperature and accessible spectral radiance. At least five independent wipes per formulation; retain >85% visible transmission and <3% haze on the same coupon.
2. For conditional patterned writes measure complex Fourier response including absorptive and interface terms at 1.596 µm, then angle detuning, rise/erase, persistence and cycling. Seek reversible 8 nm optical-path amplitude over the useful aperture. Establish material phase by interferometry rather than inferring it solely from first-order power.
3. For primary uniform pumping measure emission, guide coupling with calibrated leakage collection, decay versus distance, and absolute extraction versus angle, polarization and wavelength. Demonstrate a reversible frame-controlled liquid outcoupler at fixed pump; repeat after removing the liquid to exclude substrate guiding. Require ≥90% loss of commanded excess after removal.
4. Add a second command while holding the first requested intensity fixed. Measure the full incremental response and leakage with held-out commands over time and independent wipes. Require task-level watts and contrast together with ≤10% perturbation of the held port as a proposed screening gate. Advance to sensor fields only after this test.

**Stopping result:** no reviewed exposed wipe demonstrates both increased useful power and independent steering. For branch A the discovery is large reversible micron-period complex phase modulation *and* a multiplex response whose off-diagonal terms remain small. For branch B it is sufficient guided capture, propagation and spectrally selective tunable extraction in the same transparent free film. Raw birefringence or total fluorescence alone qualifies neither.

Reproduce from repository root with python3 -m workspaces.liquid_display.amplification.run after Phase XXI's sensor archive exists. Requires NumPy, SciPy and Matplotlib.
