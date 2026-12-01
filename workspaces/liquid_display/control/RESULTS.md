# Closed-loop liquid optical control results

**Angular addressability is the limiting result.** The bench-oriented orientation and colloid hypotheses deliver 3–4 independent modes in a 60 Hz exposure. The favorable selective-domain cases deliver 20–33 under the assumed optical gain and noise. The strongest nominal case counts the intensity integrated over a single green frame. It explicitly grants 64 repeatable liquid domains with different resonances, narrow output lobes and the required virtual-image ray curvature. Those properties have yet to be demonstrated together in an exposed wipe-on film.

## Independent angular modes

All new finite-exposure comparisons use the same shared RMS electrical envelope budget. The earlier rim result uses a relative 1% criterion because it has no absolute measurement calibration. Its numerical rank and condition were reproduced with the original ray model.

| Model at 15° | Steady, carrier-averaged | One held command, 60 Hz | Multiplexed 60 Hz exposure | Fresh calibration after drift | Stale calibration certificate | Multiplexed condition |
|---|---:|---:|---:|---:|---:|---:|
| Existing 24-port rim optical reference | 3 | — | — | — | — | 16.7 at 1% |
| Uniform intensity response | 1 | 1 | 1 | 1 | 1 | 1.0 |
| Reversible orientation | 6 | 3 | 3 | 3 | 1 | 6.4 |
| Resonant colloid | 9 | 4 | 4 | 4 | 3 | 6.9 |
| Selective liquid domains | 32 | 25 | 20 | 20 | 11 | 8.6 |
| Optimistic selective domains | 46 | 42 | 33 | 34 | 24 | 6.8 |
| Optimistic domains with unsaturated square-law response | 46 | 42 | 33 | 34 | 24 | 6.8 |

The independent variables are perturbations about a biased waveform and include signed intensity changes. The rank establishes local linear independence under the chosen threshold. It leaves absolute brightness, contrast against the outside world, reachability of arbitrary nonnegative images, and in-use calibration as separate requirements.

Temporal multiplexing changes which combinations enter the exposure. It reduces measured exposure rank compared with the held-input case in both selective-domain models. For the uniform model, a gated detector reports eight independent time samples while the retina still receives one angular pattern. Removing the saturating nonlinearity has little effect on these counts. Selectivity and narrow angular lobes produce the rank gain in this parameter sweep.

At 60 Hz sinusoidal envelope modulation, the carrier-averaged model retains 1 mode for orientation, 2 for the colloid, 18 for selective domains and 35 for optimistic domains. At 240 Hz these drop to 1, 0, 0 and 6 respectively. These are small-signal modulation tests, distinct from frame-exposure rank. For the optimistic case, reducing noise tenfold raises exposure rank at the 16 × 16 sampling grid to 64. Increasing the assumed noise tenfold reduces it to zero. Three independently seeded simulations give 32–33 nominal modes. Halving the assumed drive voltage drops the optimistic exposure rank to nine. At one-quarter of that voltage, every mode falls below the threshold. This illustrates how directly the rank depends on the unmeasured drive-to-order efficiency.

### Rank targets

The most optimistic 60 Hz results below are evaluated at the corresponding target grid, 15° field and 1 m. The ideal column grants one independently powered channel per bin and uses the same total generated light, probe amplitude and optical noise assumptions. At 1024 and 4096, fixed total light and the assumed noise place even the ideal independent channels below the criterion. These thresholds would move if photon budget or measurement noise changed.

| Rank target | Monochrome grid | Optimistic modeled rank | Ideal rank at same noise | Values/s at 60 fps | Maximum first-order τ for single-beam 1% settling |
|---:|---:|---:|---:|---:|---:|
| 16 | 4 × 4 | **16** | 16 | 960 | 226 µs |
| 64 | 8 × 8 | 49 | 64 | 3,840 | 56.5 µs |
| 256 | 16 × 16 | 33 | 256 | 15,360 | 14.1 µs |
| 1024 | 32 × 32 | 28 | 0 | 61,440 | 3.53 µs |
| 4096 | 64 × 64 | 13 | 0 | 245,760 | 0.884 µs |

The settling column assumes a single sequential steered beam and no reset overhead. Parallel channels could relax cadence per beam, but would still require distinct simultaneous optical control. The 16-mode result establishes a simulated 4 × 4 target under the optimistic assumptions. No nominal run on its corresponding target grid reaches 64. The higher targets need many more accessible physical degrees of freedom as well as optical power, calibration and bandwidth.

## Retinal reconstruction and FPGA results

The loop was evaluated on moving glyphs and a glyph-to-ring transition at 60 fps, 15° and 1 m. Lower normalized RMS error is better. The same optimistic material, nominal optical gain and target were used across hardware and algorithm paths in the first six rows.

| Control | Normalized RMS error | On/off retinal contrast | Correlation |
|---|---:|---:|---:|
| FPGA open loop | 0.731 | 0.305 | 0.454 |
| FPGA closed loop with unsaturated inverse | 0.708 | 0.280 | 0.535 |
| **FPGA nonlinear predictive control** | **0.619** | **0.396** | **0.677** |
| FPGA alternating tone groups | 0.831 | 0.362 | 0.475 |
| Embedded GPU + FPGA neural warm start and predictive correction | 0.713 | 0.304 | 0.483 |
| MCU-only nonlinear predictive control | 0.675 | 0.342 | 0.563 |
| FPGA predictive control, resonant colloid | 0.727 | 0.163 | 0.540 |
| FPGA predictive control, reversible orientation | 0.743 | 0.138 | 0.478 |

The FPGA improved the optimistic model’s image error by about 15% relative to its frozen open-loop inverse. The neural run used two projected corrections per update, and the conventional run used eight. The result compares these particular latency and compute allocations. The filter estimates one drift coordinate using an approximately correct plant model. Its low simulated state error is conditional on that prior. Eight intensity pickups do not measure all 64 domain states or reconstruct arbitrary phase.

The retinal geometry sweep includes 4, 8, 16, 32 and 64 samples per side, 15–90° fields and 0.5 m, 1 m and infinity focus. At 15° and 1 m, the direct bounded-domain fit reaches normalized errors of 0.017, 0.017, 0.285, 0.556 and 0.558 with increasing image resolution. These fits grant direct domain control and give a ceiling above the RF-controlled images. Wide-field trials redistribute the granted lobes across the new field and therefore show an optical sensitivity, without predicting a widened field on one real coating. The original ray model supplies defocus for the surface-emission component.

### Hardware and calibration budget

| Architecture | Ports × tones | DAC / ADC | DAC per port | Timing jitter assumption | 256-bin command latency | 4096-bin command latency | Off-frame / local |
|---|---:|---:|---:|---:|---:|---:|---:|
| MCU | 4 × 8 | 12 / 12 bits | 12 kS/s | 500 ns | 14.20 ms | 171.49 ms | 0.65 / 0.355 W |
| FPGA | 8 × 8 | 16 / 16 bits | 48 kS/s | 10 ns | 1.21 ms | 11.04 ms | 2.50 / 0.525 W |
| Embedded GPU + FPGA | 8 × 8 | 16 / 16 bits | 48 kS/s | 10 ns | 1.04 ms | 1.44 ms | 12.50 / 0.525 W |

The eight physical excitation ports carry 64 complex envelopes. Their 128 real command coordinates do not establish optical rank. At 256 bins the FPGA budget needs about 377 MMAC/s and 96 KiB for the modeled dense matrices. At 4096 bins this rises to 4.15 GMAC/s and about 1.03 MiB. The modeled stand-alone FPGA has 225 KiB equivalent on-chip memory. That workload needs more memory and throughput, or host rendering with FPGA timing. This 4096-bin compute budget still uses a 64-state material. A dense 4096-state inverse would scale well beyond it.

The FPGA stream needs about 1.04 Mbit/s for timestamped host commands, 84 kbit/s for sampled optical and pupil feedback, and 6.14 Mbit/s payload on the local DAC interface before SPI overhead. The nominal 48 kS/s DAC path leaves about 6.2 µs per update after the modeled serial loading and settling allowances. The 3.84 kHz maximum carrier and 240 Hz maximum envelope bandwidth imply a nominal 4.08 kHz analog passband. Command latency includes modeled compute, transfer and link delay. The actual simulator dispatches commands on 2.083 ms slot boundaries. Pupil acquisition and retinal exposure contribute additional latency. The thermal foldback case compares the 0.525 W baseline at approximately 15.8 K steady local rise with a 14 K design budget. Both are lumped thermal estimates. Pump foldback reduces incident power from 21.0 to 9.28 mW and local draw to 0.467 W. The normalized image error is nearly unchanged because the target brightness scales with available pump power.

Identification uses 256 exposures, one positive and one negative exposure for each of 128 real drive coordinates. Settling budgets are about 12.8 s for fast selective domains and 69–71 s for the slower prototype mechanisms, per operating point. From 32 time samples, eight broad detector channels expose eight reliable fast-domain state directions at the assumed noise. The bench camera supplies the full angular response used to test rank. A reproducible matrix demands system-specific bias, noise, motion and repeat-wipe characterization.

## Coherence and physical limits

- **Coherent phased array.** This branch requires controllable relative optical phase across the pupil. Independent spontaneous emission has zero relative-phase control rank. The broad 30 nm emission example has a coherence length of about 9.4 µm. Cooperative or cavity emission could supply coherence, but independent phase actuation would still have to be measured. At 532 nm a 15° field has a pupil-plane phase sampling pitch near 2.0 µm. The coherent positive control gives a much narrower angular glyph and grants a phase-addressable pupil. It uses a reference interferometer to reconstruct seven slowly varying aberrations. At the 256-sample pupil grid, 150 nm RMS path drift reduces target power from 85.8% to 45.7%. Reference-based correction restores 85.8%. The refined 384-sample calculation gives 87.2%, 47.8% and 87.2%, respectively. It provides no evidence that the liquid can write the underlying hologram.
- **Incoherent directional light field.** This branch can form a virtual image without optical mutual coherence if physically distinct angular lobes produce the right ray directions across the pupil. A single uniform dipole orientation changes the shared radiation envelope. It cannot supply fine, distinct retinal angles. Real angular maps, pupil coverage, cross-talk and étendue determine whether those directions carry useful flux.
- **Material versus electronics.** Narrow resonances help separate field responses and impose a ring-up time. The fastest modeled selective film gives each resonance 55 Hz width, corresponding to about 5.8 ms on-resonance amplitude time constant. Its approximately millisecond orientation time is already an aggressive separate assumption. An FPGA can shift carrier phase deterministically within a clock tick. It cannot bypass either material time constant or create a new optical coupling.
- **Retention and transparency.** The model-selected illustrative point at 90 Pa·s, 10 µm and 0.2 vol% screens near 98.7% retention, 92.1% transmission and 102 µW green generation with stronger simulated gain. Its screened rank reaches 52 using the optical-power proxy. It inherits the optimistic resonance and angular hypotheses, and the retention scaling omits new formulation rheology and wetting. High viscosity, resonance contrast, scattering and rapid reversible response should be measured on the same formulation.

The physically plausible shortlist is an FPGA bench instrument with a uniform-pumped carrier and orientational comparison first, a frequency-selective colloid second, and frame-driven acoustic or optofluidic wavefront control third. Liquid laser/cavity and cooperative exciton routes remain exploratory coherent branches. The narrow-domain case establishes a numerical target for what the material would have to deliver. A matching wipe-on formulation remains to be demonstrated.

## Numerical verification

The finite-difference check agrees with tangent propagation to 3.4 × 10⁻¹¹ relative RMS. Refining the exposure integration from 16 to 32 subdivisions per control slot changes the matrix by 2.8 × 10⁻⁴ relative RMS and leaves the optimistic rank at 33. Separately, changing the angular measurement grid from 16 to 24 and 32 bins per side changes the effective count to 31 and 28 from 33. The absolute threshold is per bin while the generated power is shared. This is an angular-bin and noise sensitivity, separate from integrator convergence.

[Methods, hardware BOM and primary literature](README.md) · [Run manifest](../../../build/experiments/liquid-coating/closed-loop-liquid-zeac7gbt/manifest.json) · [Rank and bandwidth plot](../../../build/experiments/liquid-coating/closed-loop-liquid-zeac7gbt/control-rank.png) · [Closed-loop retinal reconstructions](../../../build/experiments/liquid-coating/closed-loop-liquid-zeac7gbt/closed-loop-retina.png) · [Resolution sweep](../../../build/experiments/liquid-coating/closed-loop-liquid-zeac7gbt/retinal-resolution.png) · [Coherent phase comparison](../../../build/experiments/liquid-coating/closed-loop-liquid-zeac7gbt/coherent-retina.png)
