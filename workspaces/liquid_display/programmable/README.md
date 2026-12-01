# Phase XIX | Programmable HUD and the wet-versus-dry decision

**Commercial decision.** A removable microdisplay, powered relay and see-through combiner can replace the indexed mask for programmable content. Start with a dry control. The wet version is an experiment requiring positive incremental value. The smallest plausible wet advantage is a passive index-matched contact at a detachable glass coupling shoe. That is a local fluid bridge: only its perimeter and the surrounding wipe are exposed. If every functional area must have an air-facing free surface, the bridge is a constraint relaxation and no commercially meaningful liquid advantage has been established. The separate [projector-free research branch](../symbol_hud/README.md) retains uniform pumping and open liquid.

|Architecture|Function, packaging and constraint decision|
|---|---|
|Uniform liquid beacon|Brightness only; uniform non-image-bearing pump. Original projector-free case.|
|Indexed reticle|Eight stored glyphs; moving selector and relay need repeatable focus/index. Adds manufactured image formation.|
|Solid-state glyph bank|Individually driven LED behind each of eight masks, imaged to a common pupil with registered paths. Electronic switching removes motion; mask, selector and combiner remain manufactured image optics. Fixed vocabulary, no raster backplane required.|
|Visible PIC|Steer or switch selected output beams; drawing requires time sequencing, modulation and pupil optics. Manufactured waveguides/outcouplers and image-bearing excitation relax primary constraints. Packaging, source coupling, phase calibration and sidelobes dominate risk. RGB beam steering has experimental support. [Experiment](https://opg.optica.org/ol/abstract.cfm?uri=ol-50-19-6065)|
|Miniature display + relay|Programmable symbols, segments and raster in one engine. Explicit projector and manufactured pixel backplane. A 640×360 DMD/LED evaluation engine exists as a bench reference; its specified lumens cannot be converted to eye brightness without relay étendue. [TI guide](https://www.ti.com/lit/ug/dlpu049c/dlpu049c.pdf)|
|Liquid-assisted combiner|External engine supplies the image. A selective reflective coating might replace a pickoff only if efficiency, angular bandwidth and ghosting pass. A coupling fluid can instead improve a detachable contact. Both retain manufactured image optics.|
|Conventional dry HUD|Same removable engine, relay and pickoff, same stock lens and mechanical stops. Uses projector and backplane; independent of any coating.|

## Paired material comparison

Use the same input image, source current, angle, focus, aperture, ambient and pupil position; disable automatic brightness. Measure incremental pupil watts, contrast, half-power field, usable pupil area, spectral transmission, haze, and compatibility with representative curved and AR-coated stock lenses. Record excitation on and off for every material and dry control. Screen uses existing candidates only.

|Coupon|Expected paired effect and discriminating test|
|---|---|
|Bare ordinary glass|Baseline including its actual AR treatment; a separate uncoated reference permits a Fresnel check.|
|Fluorescent wipe|A uniform pump adds measurable radiance but generally adds a veil to a projected image. With added background V, contrast becomes ΔL/(B+V). Test whether contrast improves at matched electrical power and measure pump leakage.|
|Cholesteric liquid|Selective reflection could redirect an image-bearing polarized band. Measure polarized spectral/angular return into pupil against loss of scene transmission; record off-axis color shift and domain texture. A clip reference pickoff must remain fixed during paired tests.|
|Index matching liquid|For n=1.5 glass at normal incidence, each air/glass interface loses 4%. Removing two dry contact interfaces could increase direct transmitted power by 1/0.96²−1 = 8.5% in that path alone, ignoring multiple reflections. A free air/liquid/glass wipe of matching index still has an air interface; predicted direct gain is zero in the lossless uncoated limit. Filling an AR-coated interface may worsen it. Matching fluids exist, but wipe stability and compatibility are unknown. [Manufacturer data](https://www.cargille.com/matching-liquids/)|
|Directional colloids|Redistribution may increase centered watts while reducing edge coverage and increasing haze. Integrate a pupil scan, measure contrast across the field, and compare at fixed source power. No supported numerical gain coefficient for this wipe.|

## Outdoor optical budget

The executable uses a 12° × 6° monochrome field, 128 × 64 samples, a 3 mm eye pupil and a Gaussian retinal blur σ=0.65 pixel. It compares 3, 7 and 11 mm circular exit pupils at the same total emitted image flux. This ideal top-hat expansion conserves power and omits real relay losses. The assumed 3 mm baseline stroke adds 3,000 cd/m² before blur; 11 mm expansion leaves 223 cd/m² across ±4 mm shift. At 10,000 cd/m² transmitted ambient that gives ≤2.23% Weber contrast. A 30% illustrative outdoor target would require at least 13.4× more flux for that eyebox, before blur. At 100 cd/m², dimming is preferable. Pupil power integrates radiance over angular pixels and overlapping pupil area. The CSV contrasts use nominal ambient; veiling glare would reduce them. Luminous efficacy assumes green 680 lm/W. Fixed total light trades eyebox for brightness. A tiled pupil expander can introduce gaps, ghosts and nonuniformity; a removable larger relay trades package size for clear aperture. Pupil steering avoids continuous expansion but requires eye tracking and an eye-loss fallback.

For 2 m virtual focus, a 20 mm thin lens requires 19.802 mm object distance. At 14 mm relief an 11 mm exit pupil and 12° field require roughly 14 mm clear span in an unobstructed near-eye plane. A 12° object field at 20 mm focal length requires ~4.2 mm active width. Verify both principal meridians on each prescription coupon. The rendered comparisons predict image contrast; no wearer recognition rates are available. Use blinded camera replay of orientation, distance digits and alert labels with blank trials and confusion intervals across the outdoor sweep.

## Interface and synchronization

The script renders the same version of waypoint 7 for two devices with different positions and headings. Glyph-only mode communicates a coarse turn; seven-segment mode adds distance; raster mode adds heading, peer count, thermal/depth annotations, RF bin occupancy and link state. RF occupancy summarizes thresholded receiver bins in the observation window; it cannot identify an emitter's position. Link state and authenticated peer count are communications observations. Thermal excess and a proximity flag are derived from sensor readings. Range to a shared waypoint and turn direction are inferred from local pose in the shared coordinate system. The synthetic inputs exercise rendering only. For a network prototype exchange opt-in waypoint IDs, anchor IDs, revisions, expiry, timestamps and uncertainty, and freeze or suppress uncertain/stale annotations.

## Prototype budgeting

These are one-off planning allowances in USD and target envelopes, not distributor quotes or achieved packaging. Budget a single monocular optical path with tethered power and host.

|Subassembly|Allocation|Electrical estimate|Design target / work|
|---|---:|---:|---|
|Green-capable engine + driver|150–500|0.5–2 W|4.2 mm useful image width; bench EVM can sit off-frame|
|Relay, combiner, stops, clip|100–350|passive|Fold nominal 20 mm optical path into ~35 × 22 × 18 mm target; ≥14 mm near-eye clearance|
|Processor, IMU and radio|40–120|0.2–0.8 W|Pose timestamps, display timing and synchronized waypoint IDs|
|Interface board, housing, wiring|50–200|0.05–0.2 W|Alignment shims, power monitoring and repeatable removal|
|Liquid trial and detachable shoe|20–100|passive|Match curvature/material and control bubbles and wet gap|
|Optional depth, thermal and RF inputs|200–900|1–4 W|Use off-frame development modules or connected-device reports|

Dry base $340–1,170 and 0.75–3 W; passive wet variant $360–1,270. Laboratory instrumentation, engineering time, batteries and tooling excluded. A 3 Wh supply at 80% usable energy gives ~0.8–3.2 hours for the base. Treat base electrical input as an upper bound on dissipated heat; a 10 K rise at 3 W would require ≤3.3 K/W to ambient. This is a thermal design requirement, not a measured frame temperature. A custom glyph module can simplify the controller but incurs mask alignment and nonrecurring tooling; a PIC adds wafer fabrication, optical packaging and test. Standard engines minimize first-prototype integration effort.

## Coupon gates

1. Mount dry engine, pickoff and coupon on repeatable stops. Calibrate output radiance, focal plane, distortion, eye relief, source watts and thermometry. Measure pump leakage and wavelength-resolved radiance at accessible positions, including maximum output and fault conditions. Determine the applicable spectral/time-weighted exposure limit and measurement aperture for the selected source before testing beyond coupons. Integrated pupil watts alone cannot establish exposure margin. [IEC lamp assessment scope](https://webstore.iec.ch/en/publication/7076)
2. Randomize dry/wet sequence with cleaning blanks, at least five independent wipes per material and multiple unmodified lens types. Distinguish free film from a fluid-filled contact. Measure full paired position/field maps, thermal rise, transmission >85%, haze <3%, residue, run-off and optical drift. Test removal and reseating separately from reapplication.
3. Prespecify commercial gate: lower paired 95% confidence bound above +5% pupil power at equal source watts, or equivalent power saving at matched contrast, across the intended usable eyebox. Require preserved recognition, field and transmission/haze; report any failed lens class. Re-evaluate if extra alignment or cleanup exceeds the value of the gain. No formulation currently passes on measured data.
4. Replay captured interfaces for blinded scoring, including 10,000 cd/m² and ±4 mm positions. Measure power, temperature and spectral exposure at the winning drive setting. Continue dry if the liquid adds no reproducible benefit. All physical optical and chemical work is restricted to unworn coupons.

Run `python3 -m workspaces.liquid_display.programmable.run` from the repository root with NumPy, SciPy, Pillow and Matplotlib. Outputs are under build/experiments/liquid-coating/phase-XIX.
