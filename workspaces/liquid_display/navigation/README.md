# Phase XVII | Navigation first

**Commercial target.** Start with a monochrome, head-fixed turn cue and a status beacon. Add world-registered markers only after demonstrating independently selectable angular output. A wipe with only brightness modulation is a plausible notification lamp. None of the screened materials has demonstrated recognizable directional glyphs in the specified open-film geometry. A fixed engineered symbol could encode a detailed shape in one channel; eight such shapes could support eight alternatives if each has a selective actuator. Conversely eight independent spots may form no recognizable compass symbol.

## Optical design and bench gates

The following are proposed engineering targets for coupon evaluation. Use a 12° square field, 3 mm pupil at 14 mm relief, and a single green emission band. For a 2° glyph with five stroke positions, 0.4° is one stroke and 0.2° is a two-sample pitch. At 546 nm the corresponding Rayleigh aperture is 0.19 mm. A general sampled field would require 60 × 60 angular bins; a bespoke arrow stencil can use far fewer drives. The simulator deliberately uses larger central symbols on a coarse grid to evaluate shape loss. A fixed 2 m plane demands 0.5 D wavefront curvature. Test at 0.5 D and infinity eye focus; their geometrical defocus difference across a 3 mm pupil is about 0.086°. A beacon can tolerate broader emission if it remains detectable. Movable pointers additionally require angle selection and testing between discrete positions.

Target added stroke luminance ≥0.3 times local transmitted background (Weber contrast 0.3), e.g. 30 cd/m² added against 100 cd/m²; measure again against 1,000 cd/m². Contrast is a design assumption, not a recognition threshold. Require ≥90% correct for each of eight balanced symbols in blinded classification of held-out coupon camera images, including a dark catch condition, ambient changes, independent wipes and ±1 mm pupil shifts. The full pupil envelope then spans 5 mm; a 12° field requires about 7.94 mm active width at the given relief. Measure >85% visible transmission and <3% haze on the same unworn stock lens, without curing, sealing, pixel backplane or substrate patterning.

## What the controls buy

Run the module below for an eight-way template comparison of four arrows, ring, plus, alert and diamond. The physical null uses the inherited ray model at 2 m eye focus with identical uniform drive everywhere. Each higher-count comparator assumes independently variable angular tiles at fixed focus, fits bounded nonnegative tile means and applies a Gaussian retinal blur (0.65 simulation pixels). These idealized external image-forming comparators relax projector-free operation. Template cosine similarity must beat every other target strictly to score; relative RMS retains brightness errors. Neither score establishes human recognition. Fine distinctions, shifted shapes and distance digits require separate held-out tests.

|Workload|Specific capacity assumption|
|---|---|
|Fixed turn, compass and status|Four cardinal turn stencils plus one alert need five independently selectable stored patterns under one-hot addressing. A single flashing channel can report one event.|
|Movable waypoint|16 × 16 selectable bearings give 256 alternatives, or 0.75° pitch over 12°. A true two-axis scanner could place one icon with two controls plus brightness; simultaneous points need separate channels or time multiplexing.|
|Distance|Two seven-segment digits require 14 independently gated segments plus an optional units indicator. Four distance bands can instead use four coded indicators.|
|Sparse environmental annotations|Four anchored sites with a choice of three independently gated feature stencils each use 12 channels. Arbitrary relocation requires steering.|
|Simplified contours|A library of 32 known outline fragments uses 32 switches. Arbitrary binary outlines on a 16 × 16 raster need 256 individually settable bins for unrestricted masks.|
|False color|A 16 × 16 RGB overlay uses 768 independent intensity values per frame. Fixed palettes can reduce data bits; they still need visibly distinguishable output colors.|
|Continuous sensor imagery|Even 60 × 60 monochrome uses 3,600 independently variable samples, 108,000 values/s at 30 Hz. RGB triples this. Sparse sequence codes do not provide simultaneous video.|

The conditional sweep covers 2×2, 4×2, 4×4, 8×4, 8×8, 16×8 and 16×16 tile grids. Equal channel counts allocated to digit segments, steerable spots or whole stencils yield different interfaces.

## Material and hardware decisions

1. Globally excited fluorescent colloids or reversible LC/QD fluorescence are the first beacon coupon. Detectable modulation remains conditional on radiometry, ambient and wipe stability. Independent direction assignment is unproven. [Magnetic fluorescence experiment](https://doi.org/10.1039/C4SM02015D)
2. An emissive supercrystal or cholesteric droplet may favor a fixed direction or spectral line. A lobe reaching the pupil provides no intrinsic arrow outline. Global rotation could move a lobe but needs measured angle, repeatability and pupil retention. [Supercrystals](https://doi.org/10.1039/C8TC04780D) · [Droplet lasers](https://doi.org/10.1364/OE.18.026995)
3. Liquid guides, GRIN flow and LC networks remain conditional for transport. Flow channels, confinement and spatial writing used in experiments conflict with the open wipe or primary excitation. Disorder calibration needs multiple stable inputs. [Prior mechanism review](../collective/README.md)

Minimum frame prototype: dimmable flood source matched to measured pump absorption, monitor photodiode, removable field actuator only for a measured material response, timestamped IMU, tracking camera, processor and authenticated radio. No justified pump power specification exists until efficiency and ambient contrast are measured. Bench instrumentation needs a radiometrically calibrated camera behind a translated pupil stop and selectable focus, plus spectral transmission and haze measurements. Conditional patterned pumping relaxes uniform excitation and introduces an external image writer; conditional projected or relayed stencils add manufactured image-forming optics. Neither is a primary product validation.

## Shared map and sensor pipeline

Visible and NIR cameras measure band-limited reflected radiance under their respective illumination; thermal IR measures emitted and reflected thermal radiance; depth provides range with validity and uncertainty. Mount sensors externally with suitable windows. Store per-sensor intrinsics, distortion, rigid extrinsics and acquisition timestamps. Back-project using valid depth, transform to the shared anchor, and reproject into each eye at display time. Suppress occluded or stale features. Thermal boundaries without reliable range can be bearing-only local annotations. The comparison image uses a synthetic aligned scene; emissivity, real noise, occlusion and cross-band registration require bench data.

Use opt-in groups with authenticated membership, revocation and local-only raw frames by default. Exchange waypoint ID, frame ID, timestamp, position, covariance, author, expiration and revision. Use server-ordered revisions with tombstones and reject stale updates after reconnect. GNSS can initialize a coarse outdoor map; use shared visual anchors and local visual-inertial tracking for registration. Reobserve anchors to detect drift. Each client transforms the common waypoint using its own predicted pose. The example waypoint 2 m right and 20 m ahead appears at +5.71° for one client and −2.14° for a second displaced 1 m right and yawed 5°.

For a 0.5° marker budget, lateral error alone must stay below 17 cm at 20 m or 1.75 cm at 2 m. At 60°/s head rotation a 0.5° timing budget is 8.3 ms if uncompensated. Allocate pose prediction and late local reprojection independently of radio traffic. Target 100–200 Hz inertial updates, 60 Hz local overlay, 10 Hz moving waypoint messages and event-driven static updates. At 1 m/s a 100 ms stale moving waypoint adds 0.29° at 20 m. Combine independent tracking, alignment and timing variances, retain systematic bias separately, and downgrade to coarse compass sectors when uncertainty exceeds the marker budget. Recalibrate frame-to-eye placement and sensor extrinsics after attachment. Validate using two moving instrumented coupon rigs and surveyed targets.

## Reproduce

From repository root run `python3 -m workspaces.liquid_display.navigation.run` with NumPy, SciPy and Matplotlib. Results are written under build/experiments/liquid-coating/phase-XVII. All earlier simulator entry points remain available.
