# Phase VII · Shuttered optical memory

The four-channel [bench specification](BENCH.md) is the primary deliverable. No measured formulation in the evidence reviewed simultaneously satisfies the write, retention, erase, transmission and open-liquid requirements. The decisive quantity is retention of a *spatial Fourier component*, measured after extinguishing every writer.

For a freely diffusing stored population, grating amplitude at wave number k decays at rate k_dark + Dk². A separate uniform erase beam can add a photoisomerization rate proportional to photon flux times the reverse switching cross-section. Under a first-order approximation, writing to 90% in 5 ms needs a total rate of at least 461/s; retaining 1/e amplitude for 50 ms permits at most 20/s. Commanded erasure to 10% in 5 ms needs at least 461/s again. At 2 µm pitch, D = 10⁻¹² m²/s alone consumes about 9.9/s of the retention budget. A 500 ms amplitude lifetime at that pitch requires D below 2.0 × 10⁻¹³ m²/s even with negligible thermal back reaction. This is the principal reason to measure several fringe periods before searching for a slower molecular switch.

## Reproduction

Run `python3 -m workspaces.liquid_display.memory.run`. Pass its new output directory to `python3 -m workspaces.liquid_display.memory.sequence OUTPUT`. Both run on CPU. The first command creates a fresh directory. The supplemental command writes sequence-specific files into that run. Archived Phases I–VI supply comparison data only.

The model transfers the Phase VI optical loss and heater budgets. At fixed total source power it forms the complex writer field from bounded arm amplitudes and phases. A saturating, phenomenological response writes the index. It then blocks the writer for 50 ms and integrates uniform probe diffraction across a 2 ms read. Thermal back reaction, diffusion, read bleaching and a mechanical translation act during storage. Translation of an isolated periodic tile changes its Fourier phase; a pure rigid translation need not change individual diffraction-order powers. The seeded synthetic rewipe changes thickness, gain variation, channel phase and temperature. The sequence model carries decayed index from one cycle into the next and applies a uniform erase interval. The static suite's previous-write state supplies a more conservative carryover challenge.

**Unmeasured parameters.** Maximum Δn 0.01, saturation irradiance 1,000 W/m², nominal 1 ms write and erase amplitude constants, 100 ms intrinsic dark lifetime, D = 10⁻¹² m²/s, 2/s probe-induced amplitude loss, 40 kJ/mol thermal activation energy and 0.5 K temperature scatter. The synthetic disturbance includes 0.1 µm deterministic displacement and Gaussian diffusion-scale translation. None is a fit to an open coating. The 4 × 5 independent sensitivity grid reports weak-grating *power* after a 3 ms write and 50 ms dark hold at 5 µm pitch. It is a target map for measurements.

## Executed results

Forty-eight constrained image fits covered four channel counts, two launch geometries and six target families at 15° full field and 16 × 16 sampling. The best relative RMS error was **0.656** against a proposed 0.30 gate. The separate moving sequence translated a spot over eight frames and then tested four sinusoidal targets. Measured fundamental amplitudes divided by requested amplitudes were **0.216, 0.017, 0.043 and 0.041** at 1, 2, 4 and 7 cycles per field. These values include the bounded renderer and background speckle. They are end-to-end contrast-transfer estimates. No tested run established usable arbitrary 16 × 16 resolution.

The hold-test cycle takes 58 ms including write, dark storage, read and erase, or **17.2 frames/s**. The recorded pupil watts apply during the read window; continuous-equivalent frame power is lower by the 2/58 duty factor. Ambient flags in the static JSON use the prior full-frame detection criterion, and should be interpreted as optimistic during short gated reads. The 3 mm pupil was tested centered and displaced 1 mm. Measurements at 0.25 m and 1 m are geometric refocus penalties on an infinity image. The single periodic tile lacks a programmable macroscopic quadratic phase and cannot establish independent finite-depth focusing or a continuous eyebox.

| Channels | Regular versus sparse unique unsigned differences | Delivered writer optical power | Typical heater load | Estimated active lane area |
|---:|---:|---:|---:|---:|
| 512 | 995 / 2,649 | 8.11 mW | 0.95 W | 67.6 mm² |
| 1,024 | 1,984 / 2,663 | 7.74 mW | 1.90 W | 135.2 mm² |

The sparse comparison uses a 37 × 37 available launch lattice. Its larger occupied span also contributes to the improvement over the compact regular array. Distinct difference vectors cannot be independently assigned. At 1,024 channels there are only 1,023 independent relative phases. Bounded random-search rendering varied amplitudes and phases for each whole image. Its failure to reach the image gate is an observed result for this optimizer, not a proof of global unreachability. Two-colour dose splitting was evaluated as an optimistic orthogonal-material limit; a balanced split maximizes the weaker of two equal-action recording rates. Spectral crosstalk and destructive readout require a measured action matrix before wavelength multiplexing earns extra channels. The floorplan omits packaging, splitter routing and stabilization. These references give no reason to commission a larger PIC before the four-channel memory experiment.

## Calibration verification

The trace-reduction tool recovered independently supplied 2.000 ms write, hold and erase amplitude time constants from synthetic calibrated power data to within 0.01 ms. Both simulation commands executed, all reported image arrays were finite, and all 20 requested sensitivity combinations were present. This verifies software behavior. Physical memory, optical safety and long-term fluidity remain bench questions.
