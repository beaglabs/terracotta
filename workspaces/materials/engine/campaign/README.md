# Continuous molecular discovery on the Apple M2

The [acoustic liquid-grating acquisition](../../inverse_optics/ACOUSTIC.md) uses the campaign database and prior pupil-power targets in a read-only companion. It ranks characterized fluids for the acoustic route and can run alongside the reference worker. The [full-aperture simulation](../../inverse_optics/CONTROLLABILITY.md) uses the same interface to evaluate additional actuation mechanisms and the complete optical frame.

The active fixed-pool campaign, model assumptions and independent optical gates are described in the [F7 packing robustness study](ROBUSTNESS.md).

The first large-scale wave evaluated 100,000 distinct molecular structures, advanced 10,000 through descriptor sampling, obtained converged conformers for 1,000, calculated contacts for 100 and simulated conditional orientational ensembles for 10. Counts refer to canonical isomeric SMILES. The library includes experimental references RM734, 5CB and CB7CB and the earlier 43 computed candidates. The remainder are proposals. The historical SQLite tables retain their original records.

The decisive result concerns the highest apparent order. For the hybrid azo ether, the 48-site host–guest chain reached mean axis order 0.98 in the two-registry model. Changing lateral contact registry alone produced a span of **0.865**. On these data, advancing that molecule as an ambient, self-ordering liquid would be premature. The output file gives the exact structures for all ten candidates, including those with weak collective order. [First-wave measurements and calculations](wave_0000.json) · [Validation and sensitivity plot](wave_0000.png)

## Live operation

The controller runs in the current macOS login session under the label `local.terracotta.molecular-discovery`. The durable state is in the [existing materials database](../../polar_fluids/materials.sqlite). The controller completes 100,000-structure waves, applies matched molecular edits to previously examined families and moves into additional scaffold banks. It records candidate provenance, molecular coordinates, stage outcomes and errors. A lock prevents two controllers from owning the campaign. Repeated stage execution reuses stored molecular work. The transient login job has no reboot or logout persistence guarantee. The database survives either event.

From the repository root:

```sh
python3 workspaces/materials/engine/campaign/status.py
python3 workspaces/materials/engine/run_engine.py --continuous
```

The second command resumes after the active controller has exited. To request a graceful stop, create `workspaces/materials/engine/campaign/pause.request`. The controller checks it between stages. Remove that marker before resuming. The process also waits between stages when macOS reports serious thermal pressure or free storage falls below the journal/swap reserve. Wave records disclose which stages are complete. The report writer checks the input counts, device error and existing formulation registrations before publishing a snapshot. Recreate the warm GPU profile with `python3 workspaces/materials/engine/campaign/endurance.py`. The engine README specifies the chemistry and Metal environments.

## Chemical coverage and screen design

The ten first-wave generator families span aryl ester polar mesogens, chiral azo switches, responsive dimers, tricarboxamides, odd-spacer dimers, substituted tetraphenylethylenes, polar oligoesters, H-bond donors, chiral dopants and hybrid azo ethers. Later banks introduce pyridyl, ethynyl, biaryl, ether, stilbene, ester, thioether, amide, benzyl ether, ketone and oxadiazole motifs. Programmed bond edits diversify earlier representatives. Full chemical identities and parentage are available in `ls_library` and `ls_mutations`. Family names describe a design hypothesis. Symmetric substitutions can eliminate a nominal stereocenter, and unspecified stereochemistry remains unresolved.

RDKit sanitizes structures and removes duplicate canonical identities. The filters require a connected neutral molecule, no unpaired electrons or O–O bond, molecular mass of 120–950 Da, at most 32 rotatable bonds and a synthetic-accessibility estimate of at most six. This excludes several obvious stability and accessibility problems. Hydrolysis, photofatigue, crystallization, synthesis routes and phase stability need separate evidence. The filters target the neutral mesogenic search space and leave ionic chemistries in the historical archive. [Synthetic accessibility method](https://doi.org/10.1186/1758-2946-1-8)

Seven standardized descriptors quantify mass, lipophilicity, polar surface area, rotatable bonds, ring count, H-bond donors and estimated synthetic accessibility. Seeded reference points divide descriptor space into 32 cells. A round-robin selection across family and occupied cell preserves diversity. Within strata, hashed identity breaks ties reproducibly. Three ETKDG embeddings and MMFF94s relaxations evaluate each candidate at the geometry stage. One candidate in the first wave failed all three convergence checks and a subsequent candidate filled the available slot. Three conformers provide limited coverage of flexible dimers. Fractions passing each stage reflect resource allocation as well as eligibility.

## Apple Silicon execution

Four CPU processes enumerated the first library at approximately 2,090 unique structures/s during generation batches. With 8,192 rows per batch, the custom MLX Metal kernel took 0.306 ms on real descriptors versus 1.73 ms for fused MLX expressions and 8.83 ms for NumPy. Maximum absolute squared-distance error was 1.63e−5 against float64. The complete 100,000-row scoring pass took 15 ms, excluding descriptor construction, standardization, sorting and SQLite writes. The working batch uses available VM pages, Metal's recommended working set and temporary-array footprint. The runner times backend implementations and checks results before using one. [Apple MLX custom kernels](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html)

A separate 20-second resident-input run performed 5,268 complete passes. Median throughput was 28.0 million descriptor rows/s. First- and last-quarter medians were 28.2 and 27.0 million rows/s. macOS reported nominal thermal state in all 36 samples, peak sampled system GPU utilization of 59%, and at least 1.33 GB available memory. The modest throughput decline does not identify a thermal clock limit. GPU activity belongs to the whole machine and short bursts can fall between samples. Live telemetry records available memory, memory-pressure level when exposed, thermal advisory, and system CPU/GPU activity. GFN1, GFN2, RDKit and the small transfer calculations use native CPU implementations.

## Interaction validation

Each of 100 different guests received matched parallel and antiparallel contacts against a polar host. The common geometry is the first exterior approach consistent with 3.6 Å heavy-atom and 2.25 Å hydrogen-involving floors. GFN1-xTB and GFN2-xTB each evaluate the pair and both frozen monomers. The result is an electronic interaction energy in kcal/mol. Binding free energy also depends on orientation, alternative contacts, solvent and entropy.

A fixed ridge regression estimates an energy correction. The expanded comparison uses 5CB in training and RM734 in testing, with three entirely held-out candidate families. The training set excludes any guest sharing a generic ring/linker skeleton with either component of a test complex. Removing element and bond identities for the overlap check makes the exclusion conservative. The independent S66 test trains on pairs of nonaromatic components, tests on pairs of aromatic components and excludes mixed pairs. Repeated geometries of the same chemical partners stay in the same group. The bootstrap resamples partner identities. [S66 reference geometries and quantum energies](https://github.com/psi4/psi4/blob/master/psi4/share/psi4/databases/S66.py)

| Evaluation | Train / test poses | Baseline MAE | Corrected MAE | 95% bootstrap interval for improvement |
|---|---:|---:|---:|---:|
| GFN1 approximating GFN2 on expanded contacts | 88 / 60 | 0.951 | 0.317 | 0.526 to 0.734 kcal/mol |
| GFN2 approximating independent S66 energies | 32 / 11 | 0.598 | 0.815 | −0.656 to −0.047 kcal/mol |

The first test has 30 held-out guests. The second has six distinct held-out partner groups. Acceptance requires corrected MAE below approximately kBT at 298 K and a positive lower bootstrap bound for improvement. The first correction qualifies as an emulator for these **calculated** frozen-contact energies. The second correction failed. No correction drives polar-host or bulk-phase ranking. Subsequent waves recompute the held-out tests.

## Emergent organization and its validation limits

One converged representative from each of ten families received a further 16 GFN2 evaluations over eight relative azimuths and two lateral registries. An alternating 48-site host–guest chain takes its bond energies from those samples. Relative orientations fluctuate freely. Three registry models and two boundary conditions probe sensitivity at 15, 25 and 35 °C. The free ends represent a zero-anchoring limit. The second case imposes orthogonal surface preferences of one kBT as a boundary sensitivity. Neither is a measurement of untreated glass or air anchoring. Global axis direction is unconstrained for free ends. Finite-chain axis order measures internal correlation even when global azimuth is isotropic.

The code evaluates bond correlations using transfer matrices and samples 6,000 chains using conditional probabilities. Maximum deviation from the exact mean was 0.0035 across 180 conditions. At 25 °C with free ends the predicted axis-order magnitude ranged from 0.113 to 0.983 for the mixed-registry model. The assumed alternating column omits three-dimensional packing, density fluctuations, guest partitioning, interface chemistry and crystallization. It supplies a mechanistic comparison and a numerical validation case.

A separate three-dimensional Maier–Saupe mean-field check calibrated to the reported 5CB clearing point and a single optical scale at 25 °C tests temperature dependence against the authors’ 589 nm birefringence fit. At 23 °C it gives 0.1827 versus 0.1851. At 32.5 °C it gives 0.1537 versus 0.1177. These values compare model curves derived from experimental evidence. The near-transition error limits the validity of transferring a simple ordering model even within one known host. Candidate-specific open-film predictions require independent bulk and interface data. A chemically specified lead formulation has yet to clear that gate. Eventual physical measurements remain restricted to unworn glass coupons. [5CB experiment and Table I](https://lcd.creol.ucf.edu/Publications/2004/JAP%20Li-3.pdf)
