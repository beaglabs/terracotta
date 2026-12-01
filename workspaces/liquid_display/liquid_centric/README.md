# Phase XX | A liquid-dependent waypoint indicator

The minimum supported optical function is modulated fluorescence under a uniform frame pump. A status beacon needs no image backplane; useful contrast and repeatability on a stock lens remain unverified. The next target is a single apparent dot whose direction changes under command. No screened formulation has demonstrated this on a permanently liquid, exposed wipe. The Phase XIX dry system is a negative control and historical benchmark.

## One movable indicator

Hold a uniform visible read beam stationary at 20° incidence. Cross two non-image-bearing write beams in the liquid. Their difference wavevector writes one sinusoidal grating. Change the vector to steer the diffracted read order; place the zero order outside the pupil and block it. Use a distinct write wavelength and spectral rejection. Where persistence permits, shutter both writers during readout. This is patterned optical excitation, a conditional alternative to uniform pumping. The external frame selects a carrier; diffraction within the wipe must generate the visible output. First vary one angle, then independently vary two transverse components. A brightness change or translation of an illuminated patch on the lens is insufficient: measure apparent bearing with an infinity-focused camera behind a translated pupil.

For a 546 nm read beam and ±3° horizontal scan, the tangential grating equation gives periods of 1.385–1.885 µm. Match the longitudinal wavevector in the refracting film as well. The external symmetric half-angle of 405 nm writers for those tangential periods is approximately 6.2–8.4° before longitudinal matching. Test each field angle and local lens curvature. Source angular extent sets a lower bound on dot width; angular acceptance must accommodate the read distribution.

Assume one 1° diameter dot, 3 mm pupil and 14 mm relief. The illuminated footprint must span at least 4.47 mm for the center scan or 4.71 mm including the dot edge. Add 2 mm for ±1 mm pupil translation. The diffraction-limited diameter for 1° Rayleigh resolution is only 38 µm; that small aperture cannot fill the desired pupil with a collimated beam. A larger footprint with controlled angular spread can support both, subject to collection losses.

The CPU budget uses pupil watts = added luminance × dot solid angle × pupil area / 680 lm/W. At 30% Weber contrast against 1,000 cd/m² transmitted ambient, the dot needs 0.746 nW. With 135 µW read power and assumed 25% post-order collection, the required order efficiency is 2.21×10⁻⁵. For a matched weak phase grating in an 8 µm film, efficiency ≈ (πhΔn/λ)² gives Δn ≥ 1.02×10⁻⁴. A tenfold collection loss raises this requirement by √10. These are inverse design targets, not measured material parameters. The CSV includes 100 and 10,000 cd/m².

For a 10 Hz waypoint update allocate 50 ms to settling: a first-order actuator needs τ ≤ 22.8 ms for 10–90%. A delayed 1 ms read retaining ≥90% of the written amplitude needs τ ≥ 9.5 ms. Diffusive decay at period 1.6 µm would require D ≤ 6.8×10⁻¹² m²/s for this retention. Continuous writing or active erase changes the timing budget. Require >85% whole-lens visible transmission, <3% haze, and no curing or containment. Measure index response, order efficiency, angular acceptance, latency, optical exposure and thermal drift on the same open film.

## Decisions from earlier phases

|Liquid response and frame control|Closest function and missing evidence|
|---|---|
|Directional fluorescence under electric or magnetic alignment|Beacon. Rotating broad lobes may change brightness. Require a measured change of apparent bearing throughout the pupil.|
|Dynamic LC structures and edge fields|A global field can tune an existing director texture. High spatial frequencies from rim electrodes decay into the interior; tuning a pre-existing liquid grating is more plausible than electrically drawing micron fringes from the rim. Cell results require replication without alignment substrates.|
|Photochromic resonators and reconfigurable diffraction|Delayed single-carrier readout is the closest conditional routing experiment. Demonstrate index change, cycling and micron-scale retention at one period before building steering hardware. Spectral selection alone supplies no direction.|
|Liquid waveguides|A guide also needs selective outcoupling and propagation over the active footprint. Flow channels and confined LC guides do not establish open-film routing.|
|Collective emissive apertures|A narrow collective mode could supply one beam. Under one linear scalar pump a fixed mode changes amplitude only. Show independent control of the exit wavevector.|
|Hybrid emission and diffraction|A liquid source plus a liquid grating could route internal light. Diffuse, broadband illumination dilutes angular contrast. Measure passive diffraction and fluorescence separately before multiplying efficiencies.|
|Acoustically driven free surface|A distinct coupling route: mechanical excitation creates a liquid phase grating. Demonstrated millimeter periods imply ~0.03° first-order deflection at normal incidence in green. Micron periods for the proposed geometry, viscous damping and propagation across the wipe remain unverified. Test dry substrate diffraction at identical drive. [Free-surface experiment](https://doi.org/10.1088/0957-0233/17/6/037) · [Film experiment](https://journal.hep.com.cn/ol/EN/10.1007/s11801-013-2361-7)|

The wavevector relation, conservation of power and the fixed-pattern limit of scalar linear control constrain any formulation. Insufficient modulation, domain texture, weak retention and damping are formulation-specific. [Continuous liquid models](../continuous/README.md) · [Frame-field models](../control/README.md) · [Collective apertures and avatar research](../collective/README.md)

## Unworn-coupon progression

|Level|Proposed pass condition|
|---|---|
|1. Status|Detect modulated emission against ambient on at least five independent wipes. Compare blank, pump leakage and emission spectrum.|
|2. Selectable directions|Two normalized angular profiles with centroids separated by ≥1°. Measure power independently of centroid.|
|3. One waypoint|Hold read source fixed. Command center, edges and diagonals in two axes; require ≤0.25° centroid error, ≥6 dB desired/strongest in-pupil ghost and ≥90% loss of commanded excess power upon removal. Repeat at shifted pupils.|
|4. Multiple indicators|Hold one dot fixed while moving or blanking another. Multiplexed gratings share modulation budget; equal time slots halve average dwell. Measure cross-talk and flicker.|
|5. Glyphs|A 16-position arrow at 60 frames/s requires ≥960 settled positions/s before blanking. Test blinded recognition on captured coupon images. The 10 Hz waypoint target does not qualify glyph scanning.|
|6. Shared navigation and annotations|Two consenting rigs transform one timestamped waypoint into their own bearings. Stale or uncertain coordinates suppress steering. Thermal excess, proximity and RF occupancy can trigger temporal status codes earlier; unlocalized RF power supplies no source bearing. Test code recognition and end-to-end latency.|
|7. Coarse imagery|16×16 at 30 Hz needs 7,680 intensity samples/s for serial addressing. Require corresponding bandwidth and dwell power before attempting video.|

Use ordinary unmodified stock coupons only. Randomize write-only, read-only, both, liquid removed and rewiped conditions on identical hardware. Capture pupil-plane and angular maps; reject any marker attributable to frame leakage, vibrating glass or pupil clipping. Record film thickness, fluidity, reapplication variance and temporal stability. No physical test was performed.

Run python3 -m workspaces.liquid_display.liquid_centric.bounds from the repository root to regenerate bounds.csv using the Python standard library.
