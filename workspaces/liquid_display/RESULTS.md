# Active liquid feasibility results

**The tested architectures can produce green light in a plausibly persistent liquid layer. They cannot form a focused, independently addressable virtual image.** For a conventional full 16 × 16 frame, the controller must deliver up to 256 independent intensity values. In the central 15° field the simulated rim has four spatial modes at the liquid and three after the pupil. Uniform optical pumping contributes one common brightness mode.

## Liquid retention

The table gives the projected aperture area whose thickness remains within ±10% of the nominal 8 µm layer. These are two-dimensional simulations on a vertically oriented elliptical aperture. Gravity acts over a spherical lens cap. The liquid remains exposed throughout.

| Liquid | 1 hour | 8 hours | 24 hours | Liquid retained at 24 hours |
|---|---:|---:|---:|---:|
| 25 Pa·s nonvolatile carrier | 92.9% | 89.5% | 83.8% | 97.0% |
| 90 Pa·s reversibly associating liquid proxy | 93.1% | 92.1% | 89.6% | 98.9% |

The two aperture grids changed 24-hour mass by 0.021 and 0.005 percentage points respectively. The area estimates shifted by 0.96 and 0.63 points. The one-dimensional nominal-thickness results are more optimistic because a simplified meridian has fewer edge paths and lacks lateral wipe variation. The nominal 0.7 Pa·s cholesteric has roughly 45% liquid retention in the coarser meridian. Refinement shifts mean thickness by 1.41 µm there, so the amount of late-stage drainage and dry coverage is unresolved. The 2 Pa·s platelet-host nominal mass result was 74%, with poor convergence in the length in tolerance. These uncertainties favor measuring wetting and leveling on actual as-received lenses before selecting a host.

The simple carrier is first on the experimental shortlist because its rheological class and the separate green emitters are established. The associating-liquid proxy ranks first by the modeled retention criterion. Its terminal flow, volatile loss, compatibility and optical clarity require a real formulation. PDMS-class carrier is modeled as a generic silicone liquid. No specific ligand–carrier compatibility is claimed.

## Light, heat and control

The nominal 8 µm, 0.1 vol% InP dispersion screen gives 92.1% transmission and very low isolated-particle scatter. It excludes haze from meniscus slopes, clustering and real coating defects. An assumed uniform 405 nm pump of 15 W/m² supplies 21 mW incident over 14 cm². The model absorbs 0.30%, generates about 41 µW of green light, and predicts about 2.8 cd/m² of uniform green veil under the assumed escape distribution. This is source luminance without a spatial signal. The coating-only heat estimate is about 22 µW, corresponding to roughly 0.0015 K in the assumed convection model. Pump hardware losses and exposure limits are outside these numbers.

The inverse optical screen reaches about 1.23 mW generated light at a 20 µm, 1.26 vol% model point. It assumes isolated emitters, persistent quantum yield and dispersion to that loading. The thickness and loading reached the search bounds. The strongest result remains only an optical power screen. It leaves the rank of the control operator unchanged.

In the illustrative fluid helix, wavelength-integrated circular polarization is 0.14 at normal incidence and 0.017 at 40°. A perfectly aligned proxy reaches 0.78 and 0.062. Selective polarization changes the throughput and angular envelope. Independent spontaneous sources lack the mutual phase needed to write a common hologram. Cavities and reversible colloidal structures could select modes, but these candidates have no demonstrated mechanism to assign independent image values to those modes.

| Control operator | Effective rank at a 1% singular-value cutoff | Condition number on retained modes |
|---|---:|---:|
| Uniform pump to coating | 1 | 1 |
| 24 rim electrodes to central 15° coating patch | 4 | 77 |
| Four optimistic separable spectral channels with the same rim | 9 | 77 |
| Rim drive to nominal retinal field, 15° | 3 | 17 |

The numerical bandwidth sweep uses assumed response corners, not measured device bandwidth. The stacked spectral operator has eight retained modes at 60 Hz. For the green retinal operator, rank remains three across 49–385 sampled pupil rays. Moving the eye center by 1 mm already lowers the test-pattern correlation after recalibration. The 30°, 60° and 90° ray footprints intersect more peripheral field modes, giving ranks 5, 11 and 22 under nominal centering, still below 256. Those angles are simulated spans. None qualified as a focused display field or usable eyebox.

At 60 frames/s, an arbitrary 16 × 16 frame carries 15,360 intensity values per second. A 1920 × 1080 frame carries about 124 million before color. The wavefront sampling bound for ±7.5° at 532 nm is about 2.04 µm across a pupil plane. The 3 mm pupil contains about 1.7 million such spatial samples. This is a sampling scale for a full-pupil holographic phase plane, separate from the count of independent image values.

## Retinal image tests

At optical infinity, lens-surface emission gave an MTF near 0.00012 at 8 cycles/degree. An ideal wavefront at the correct virtual distance gave 0.897. The nominal 14 mm source distance creates a large defocus for an eye focused at 0.5–1 m or infinity. Incoherent reconstructions with bounded nonnegative output gave on-versus-off Michelson modulation of 0.144 for the rim drive, 0.304 for counterfactual perfect surface pixels, and approximately 1.0 for a counterfactual light field with independent directional channels. These are dark-background, normalized results. The rim case mainly brightens broad regions and does not resolve the glyph.

The ideal phase-only hologram controls a narrow test glyph, not a complete 15° field. It puts 82% of the modeled power into the target pixels with exact phase, 61% at 50 nm RMS optical-path error and 9% at 150 nm. This isolates the wavefront stability requirement with independent phase control granted. The exposed liquid candidates supply neither such a phase plane nor the reference laser coherence.

Start with the **carrier plus green InP** bench control and one **fluid-cholesteric comparison** under a uniform pump. Measure an empirical control-to-pupil-angle matrix before trying to optimize a display image. A useful advance would be a reversible liquid mechanism that adds independent, well-conditioned angular modes while retaining the measured wetting and transmission. The current evidence supports a wipe-on luminescent film as a test article and leaves the display unresolved.

[Research sources, assumptions and laboratory plan](README.md) · [Candidate parameters](candidates.json) · [Architecture](architecture.svg) · [Cross-section](cross-section.svg)

[2D stability](../../build/experiments/liquid-coating/active-liquid-h13fd5uw/surface-2d.json) · [Retinal reconstructions](../../build/experiments/liquid-coating/active-liquid-h13fd5uw/bounded-retinal-images.png) · [Control modes](../../build/experiments/liquid-coating/active-liquid-h13fd5uw/control-modes.png) · [Audit](../../build/experiments/liquid-coating/active-liquid-h13fd5uw/audit.json) · [Manifest](../../build/experiments/liquid-coating/active-liquid-h13fd5uw/manifest.json)
