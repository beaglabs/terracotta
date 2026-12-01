# Combiner architecture screening results

No configuration reached all three provisional targets. A thin reactive cholesteric is the strongest candidate to test if the projector can use specular reflection. No simulated material established 5% useful off-axis transmission from a 30° projector while preserving the scene. These findings apply to the screened formulations, the assumed projector placement and the measured-size pupil. They leave room for architectures with stronger angular selectivity or a different deposition process.

## What reached the pupil

For each configuration the table gives the lowest transmission and highest haze across sampled wavelengths and seeds, and the median green pupil power after per-lens angle or polarization selection. The final column subtracts the bare-glass pupil power and reports the weakest seed. Scene illumination was unpolarized. The historical spherical-silica numerical baseline remains separate from the new pupil comparisons.

| Material and collection | Minimum RGB transmission | Maximum RGB haze proxy | Median absolute green pupil power | Minimum gain over bare glass |
|---|---:|---:|---:|---:|
| Silica platelets, transmission | 91.69% | 2.68% | 0.031% | 0.029% |
| Hollow core–shell, transmission | 89.51% | 0.96% | 0.006% | 0.006% |
| Matched silica rods, transmission | 92.16% | 0.0018% | 0.000011% | 0.000011% |
| Silica–LC hybrid, transmission | 92.11% | 13.05% | 0.228% | 0.211% |
| Bottlebrush copolymer, transmission | 88.32% | 0.25% | 0.011% | 0.002% |
| Cellulose nanocrystals, reflection, 5 mm footprint | 90.38% | 0.062% | 0.961% | 0.115% |
| Reactive cholesteric, 1.4 µm thick, reflection, 2 mm footprint | 88.00% | 0.47% | 4.753% | 0.712% |
| Reactive cholesteric, 3.5 µm thick, reflection, 2 mm footprint | 81.90% | 1.63% | 5.324% | 0.715% |
| Reactive cholesteric, 10 µm thick, nominal arrest, reflection, 5 mm footprint | 65.79% | 12.80% | 2.931% | 0.796% |

The 1.4 µm reflected result above uses three independent 16 µm patches. The 3.5 µm result uses six. The smaller projector footprint lets a centered pupil collect much of the ordinary specular reflection. Bare glass already gives 4% under the 2 mm condition. With a 5 mm footprint the 3.5 µm film yielded 1.331% median absolute power against a 0.790% bare-glass reference. Raw reflection slightly above 5% therefore supplies little evidence for a 5% diffraction advantage.

Index matching gave a consistent physical result across two models. On the same 2.4 µm ellipsoid patch the fine 3D time-domain grid gave 89.92% transmission and 6.67% haze proxy in air, and 93.54% and 0.0028% in the index-1.45 matrix. Only a few orders propagate on that small patch. The larger-area thin-screen sweep also found almost no useful diffraction from the matched solid inclusions. The hollow core retained contrast and residual scatter, with weak directional coupling.

## Computational projector and image transfer

On the thin cholesteric transmission patches, a coherent projector with equal-amplitude phase control raised median green pupil power from 0.0322% for the strongest single sampled linear input to 0.0478%. Free complex amplitudes gave 0.0552%. The finite angular basis in this test differs from the broader single-angle sweep, which reached 0.0508% median with continuous polarization selection. Learning seed 31's phases gave a median of about 0.035% across the six casts including seed 31. The saved held-out statistics exclude the training cast. Channel SVD and phase-only weights are available for each realization. This gain is too small to bridge the efficiency gap.

On one 8 µm reactive cholesteric patch the reflected channel had 0.998 two-ray fringe visibility under a ±1° field shift. The largest corresponding phase change was 0.0064 rad. The transmitted channel's visibility was 0.957–0.974 and its phase shifted up to 0.067 rad. The local angular relay's MTF at 1 cycle/degree was about 0.70 in reflection and 0.10 in transmission. A specular bare surface itself preserves phase. Spatial image transfer over a macroscopic lens, arbitrary field angles, focus, ghost rejection and calibration stability remain unverified.

## Convergence and provenance

The nominal ensemble used six seeds, with smaller subsets for high-cost checks. Plan-view particle studies doubled the domain from 16 to 32 µm and doubled the optical sampling on seed 31. Chiral studies covered 4–32 µm domains. On the same 16 µm, 3.5 µm-thick cholesteric patch, raising the Fourier cutoff from 43 to 59, 75 and 91 harmonics per side moved green transmission from 84.66% to 82.43%, 82.22% and 82.12%. The haze estimate moved from 1.10% to 2.27%, 2.27% and 2.28%. The coarser ensemble haze values in the table can be optimistic. A new 32 µm texture at cutoff 79 gave 84.01% transmission and 1.11% haze. The multi-seed ranking and aperture response still depend on domain size. No numerical convergence result validates the formation chemistry.

Native S4 and the independent modal solver differed by at most 0.041 percentage points of incident power per transmitted order on the two tested polymer sections. Of 84 native three-dimensional polarization-angle checks including controls, 25 failed the energy or sign criterion. The invalid cases were platelet runs. Their powers are excluded from the summary. FDTD on the same geometries provided an independent transmission and scatter estimate. Complex-field column validation and native per-order checks have narrower scope than a full independent validation of a curved anisotropic film.

The original spherical outputs were copied byte-for-byte into a versionable baseline directory. A rebuilt, provenance-checked FDTD executable reproduced three archived metrics on the 730 nm, 0.3 vol%, seed 79, grid 112 specimen with zero recorded difference. Historical executable identities remain unknown. New native runs record compiler identification, source and library hashes, flags and executable hashes. The run manifest records software versions, input identities and output hashes.

## Decision

Test the published reactive cholesteric chemistry first as a reflective reference if the real projector, coating normal and pupil admit the specular path. The most discriminating comparison is a bare coupon, an as-cast film and the published shear-and-cure preparation at the same incident power and pupil position. Measure absolute polarized reflection, transmitted haze, pupil gain over bare glass and complex transfer across several positions on each independent cast. This separates insufficient collective order from a projector geometry that cannot collect it. If the 30° transmission placement is mandatory, the screened families do not justify a formulation scale-up.

[Research evidence and model assumptions](ARCHITECTURES.md) · [Frozen baseline inventory](../../experiments/baselines/spherical-silica.json) · [Full Pareto table](../../build/experiments/liquid-coating/architecture-bq6qwr_e/pareto.json) · [Numerical audit](../../build/experiments/liquid-coating/architecture-bq6qwr_e/numerical-audit.json) · [Run manifest](../../build/experiments/liquid-coating/architecture-bq6qwr_e/manifest.json)
