# Terracotta materials discovery engine

The active large-scale campaign runs through `run_engine.py --continuous`. Its wave reports, operating controls and validation results are in the [continuous discovery guide](campaign/README.md).

The engine searches molecular and formulation space, writes results into the existing SQLite materials archive, and runs validation before a model can support a new use. The first campaign evaluated cooperative chiral response and photoswitching. Its strongest actionable result is an optical threshold worth measuring on an unworn coupon. No formulation has demonstrated the combination of a durable ambient liquid phase, recovered optical organization on ordinary exposed glass and independent angular control.

## Run and resume

From the repository root, run the following on the audited Mac. The engine persists each evaluated molecule and its lineage. A stopped process can be restarted. An exhausted neighborhood remains idle until a new candidate, mutation or evidence is available. The process exits after a bounded run or when idle. It installs no background service.

```sh
python3 workspaces/materials/engine/run_engine.py --steps 8 --until-idle
```

The base interpreter supplies NumPy, SciPy, Matplotlib, MLX and PyTorch. Use the pinned base and chemistry requirements for another installation. The tested chemistry interpreter is Python 3.12, the base interpreter is 3.14, mlx-atomistic 0.0.1 uses 3.13, and JAX Metal 0.1.1 uses JAX and jaxlib 0.5.0 on 3.11. Create the environments below inside this directory. Invoke the controller with the base environment interpreter. Metal must be accessible to the calling process.

```sh
uv venv --python 3.14 .base
uv pip install --python .base/bin/python -r requirements-base.txt
uv venv --python 3.12 .chem
uv pip install --python .chem/bin/python -r requirements-chem.txt
uv venv --python 3.13 .metalmd
uv pip install --python .metalmd/bin/python mlx-atomistic==0.0.1
uv venv --python 3.11 .metaljax
uv pip install --python .metaljax/bin/python jax-metal==0.1.1 jax==0.5.0 jaxlib==0.5.0
.base/bin/python run_engine.py --refresh-audit --steps 8 --until-idle
```

The hardware audit also runs the matched force benchmarks. To reproduce an individual measurement, run the force benchmark with `.chem/bin/python forcebench.py Reference`, then repeat with CPU and OpenCL. Use `.metalmd/bin/python forcebench.py mlx-atomistic` for the experimental engine. Use `--refresh-md` to repeat the bulk trajectory. Reproduction requires the adjacent historical materials workspace and its archive, including the existing Maxwell solver. The simulation seeds are fixed. Device scheduling and timings vary. [Apple Metal for JAX](https://developer.apple.com/metal/jax/) · [mlx-atomistic](https://github.com/appautomaton/mlx-atomistic)

## Hardware and work assignment

This Mac has an Apple M2, four performance and four efficiency CPU cores, eight GPU cores and 8 GB unified memory. The audit ran on macOS 26.5.1 build 25F80. Synchronized medians below are warm, resident-input times. Host↔device setup, compilation and reference checks sit outside the timed loop. Peak process resident memory includes runtime libraries. Unified-memory process RSS and GPU allocator figures overlap and should never be added.

| Susceptibility kernel, 262,144 states | Time, ms | Peak process RSS, MiB | Maximum absolute error on random benchmark |
|---|---:|---:|---:|
| NumPy CPU | 2.346 | 63.0 | 2.91e−7 |
| MLX GPU | 0.732 | 85.4 | 3.11e−7 |
| PyTorch MPS | 1.103 | 256.0 | 3.11e−7 |
| JAX Metal | 0.488 | 197.2 | 1.83e−5 |

The actual parameter grid raised JAX's error to 2.295e−5, above the fixed 2e−5 absolute tolerance. MLX passed the same grid with 3.23e−7 maximum error. The router records the failed device and caches the validated selection for an unchanged audit and kernel. MLX reports roughly 10 MiB of peak allocator use. JAX device placement and synchronization are explicit. MPS fallback is disabled. These checks verify placement and result accuracy for these operations. They do not trace every driver instruction.

For a 64-site nonperiodic Lennard-Jones force call, OpenMM Reference took 0.060 ms, CPU 0.309 ms, mlx-atomistic 0.466 ms and OpenCL 0.891 ms. All matched analytic forces within 5.5e−6 reduced units. The PME bulk-liquid workload reversed the ordering, with OpenCL at 21.1 ms per 30 steps and OpenMM CPU at 21.9 ms. That small difference can change between runs. RDKit, tblite, PySCF, optimization and transfer matrices use their installed native CPU implementations. Only workloads with competing implemented backends have a measured speed comparison.

## Discovery, validation and uncertainty

The active loop starts with 24 stereospecified azo structures spanning four terminal groups, chain length, branching and fluorination. RDKit embeds and MMFF-relaxes five conformers per isomer. GFN2-xTB evaluates the lowest sampled converged geometry. An upper-confidence acquisition policy and scaffold-diversity sampling select refinements. Mutations of the nondominated parents introduce a second fluorine, replace ether with thioether, or extend an alkyl tail. Every recipe retains the 70:30 parent mass ratio after guest substitution. Uniform excitation is the primary stimulus.

The campaign refined 33 distinct proposed E/Z pairs, including nine descendants. Its two proxy-front members are the chiral nitrophenyl azo thioether and its additional fluoro derivative. E/Z dipole changes were 4.43 and 5.08 D and heavy-atom span changes 8.14 and 5.72 Å respectively. Database SMILES specify every atom, double-bond geometry and stereocenter. The proposed loading is 69.825 wt% DIO, 29.925 wt% C1 and 0.25 wt% guest. Fixed-orientation polar RM734 contacts of the former gave −6.11 and −5.12 kcal/mol in E, and −5.02 and −2.26 kcal/mol in Z. Two contacts sample packing sensitivity only. Solubility, photo-yield and F7 retention are unresolved. Re-evaluation across all sampled conformers within 3 kcal/mol of each isomer's MMFF minimum gave dipole-contrast envelopes of 0.37–4.43 D and 0.35–5.50 D for the two leaders. Across all 33 candidates, four were dominated even at their favorable sampled extremes and 29 remained eligible on these two proxies. These are finite-sample envelopes. Interaction with the host can change the ranking again.

| Validation target | Held out | Outcome and use |
|---|---|---|
| Gas-phase dipole | Four external NIST polar fragments | MAE 0.57 D, worst 1.51 D. Fragment errors do not calibrate mesogen constants. |
| Dipole-contrast surrogate | Each terminal chemical group withheld in turn | MAE 1.25 D. Only 16 of 33 fell in nominal 95% intervals. The gate switches subsequent sampling to chemical diversity. |
| Pair interaction | 34 aromatic-containing S66 complexes withheld from the fitted intermolecular model | Pair-descriptor model MAE 4.43 kcal/mol, GFN2 MAE 0.67. The learned potential fails the ranking gate. All S66 labels are high-level **computed** energies. |
| Pitch and spectral response | KPA-02 3.2 wt% pitch and 2 wt% band, using only 2.5 wt% pitch | Inverse-loading prediction 296.9 vs 290 nm. With assumed mean index 1.6, peak 760 vs ~750 nm. Same-host interpolation challenge. |
| Stimulus response | E7 twisting powers transferred to 5CB in S-1-5 and diarylethene | Five-state MAE 10.2 µm⁻¹ on the published molar scales. Largest miss 36 in the initial azo state. |
| Phase and polar order | DCM host interval transferred to LD688 blend, and KPA-02 polarization transferred to FNLC-919 | Boundary errors 8.5 and 1.2 K. Single polarization baseline misses 0.003 C/m² across different hosts and temperatures. Too few independent families for a predictive model. |

A separate azobenzene test caught a failure in the quantum energy ranking. The parent GFN2 single-point Z−E gap on MMFF structures was −4.09 kcal/mol. Gradient relaxation restored the experimental ordering but yielded only +0.97 kcal/mol. An independent density-fitted PySCF PBE0/def2-SVP calculation on relaxed geometries gave +17.21 kcal/mol. Gas-phase formation enthalpies at 298 K give +11.57 kcal/mol. These electronic-energy calculations omit vibrational and thermal corrections. Neither gap is sufficiently calibrated to infer lifetimes or a photostationary fraction. Both electronic geometries were checked for E/Z identity. [Parent calorimetry](https://researchportal.ulisboa.pt/en/publications/enthalpies-of-formation-of-cis-azobenzene-and-trans-azobenzene/)

The experimental holdouts never train the proxy. The pitch and spectral checks share the KPA family. Independent evidence for polarized organic liquids, including replicated composition–temperature boundaries, is still the bottleneck for a bulk potential. The database gates preserve failures. [NIST dipoles](https://cccbdb.nist.gov/diplistx.asp) · [S66 reference data and geometries](https://github.com/psi4/psi4/blob/master/psi4/share/psi4/databases/S66.py) · [KPA-02 measurements](https://doi.org/10.1002/adfm.202413674) · [Heliconical host comparison](https://doi.org/10.1073/pnas.1612212113)

### Bulk transport and emergent structure

OpenMM ran 64 rigid TraPPE acetonitrile molecules at 298.15 K in a periodic 1.778 nm box at imposed density 0.776 g/mL. Two constrained massive sites preserve the molecule's mass, center of mass and transverse inertia. Three virtual sites carry the published charges and Lennard-Jones parameters. An atomistic comparator thus exercises charge correlations, translation and orientational fluctuations. The 44 ps trajectory after 9 ps equilibration yielded static permittivity 37.8, versus an experimental value near 35.8. Two half-trajectory estimates were 33.0 and 30.4. The full estimate includes slower polarization fluctuations. Apparent diffusion was 2.79 × 10⁻⁹ m²/s. The short trajectory, small box, thermostat and absence of a finite-size correction limit transport inference. Acetonitrile serves only as a bulk-method control. [Force-field parameters](https://jupiter.chem.uoa.gr/thanost/papers/papers0/JCP_153%282020%29204503.pdf) · [Dielectric measurement](https://doi.org/10.1016/j.molliq.2019.111571)

A second calculation uses 36 GFN2 rigid RM734 pair contacts, spanning 12 relative azimuths and three lateral offsets. The calculated energies range from −6.66 to −0.36 kcal/mol. Integrating the registry weights at each temperature gives a torsional distribution. Sampling this distribution produces 128-site conditional columns without assigning a pitch. The equal-slice thickness comes from the calculated contact distances. The Maxwell solver consumes each actual sampled director. Across 18 realizations at 15–35 °C, R at 542 nm ranged from 7.08% to 7.20%. Much of this signal can be ordinary interface and thin-film reflection. This demonstrates a molecular-to-optical calculation with weak response. The assumed column and planar contact ensemble, achiral averaging and scenario optical indices limit its interpretation. A bulk phase, a band and glass alignment cannot be inferred from this ensemble.

A separate 3-D orientational chain with energy −J₁Σnᵢ·nᵢ₊₁ + J₂Σnᵢ·nᵢ₊₂ minimizes from disordered starts. In the infinite free chain a nonzero turn becomes favorable at J₂/J₁>1/4; the finite chain produced mean bond turns of <0.001°, 31.3° and 58.3° at ratios 0.15, 0.30 and 0.50 for seed zero with free surfaces. Competing lower planar and upper normal anchoring changed these results and reduced common order. Actual glass and air preferences require measurements. Lossless propagation conserved R+T to 6e−15. Film thickness, indices and J₂/J₁ in this sensitivity study do not identify an F7 dielectric repeat distance.

## Cooperative mechanisms and molecular conversion

The [candidate library](cooperative.tsv) and database record the host, stimulus and measured endpoint for each chemical family. Recipe rows include single-guest C3-Azo, S-1-5, diarylethene and overcrowded-alkene controls, a reversible H-bonded assembly, and a proposed pair of octyl and chiral 2-methylbutyl benzene tricarboxamides. The 14 proposed recipes include both homocomponent BTA controls. The engine also enumerates benzene-1,3,5-tricarboxamide side-chain combinations with zero through three chiral centers, both enantiomeric side chains and mixed arms. The separate eng_assemblies table carries canonical molecular structures, calculated dipoles and size. Single-conformer differences between mirror pairs indicate sampling uncertainty. The synthetic substitutions have no measured F7 response.

**Handedness.** Chiral/achiral BTA supramolecular polymers give experimentally fitted reversal penalties around 10–12 kJ/mol and mismatch penalties around 1.1–2.2 kJ/mol. A homogeneous-bias infinite Ising chain gives m = sinh(h)/√[sinh²(h)+exp(−2Ewall/RT)], h = b Emismatch/(2RT). Using the fitted parameter envelope, signed bias 0.01068 at 297.99 K produces m = 0.133–0.515. Bias here is an averaged chiral field, with complete aggregation assumed. The sweep spans endpoint energies independently for sensitivity. Correlations with temperature, finite stacks, solvent partitioning and defect kinetics are unresolved. A separate triphenylamine experiment found order extending to about 500 achiral constituents per sergeant. Both findings concern handedness. The missing quantity is ∂(1/P)/∂m in the polar host. No multiplication of measured twisting power by 500 enters the optics. [BTA experiments](https://doi.org/10.1021/ja908053d) · [Fitted energies](https://pure.tue.nl/ws/portalfiles/portal/2940059/653850.pdf#page=102) · [Triphenylamine assembly](https://doi.org/10.1039/C6SC02814D)

**Pitch.** S-1-5 has a repeatable twisting-power span of 37 µm⁻¹ on the published molar basis, with a dark-to-green span of 78. Using the archived conditional 1 mol% transfer, Δ(1/P) = −0.37u µm⁻¹ for fraction u of the repeatable switch excursion. A 7 µm film with starting director pitch 350 nm and cone angle 35° propagates through the archived full-vector Maxwell solver. The first threshold crossings are below. Actual F7 may have zero pitch response or a different band. The molecular fraction columns assume linear isomer mixing, initially pure E and a green PSS converted fraction between 0.5 and 1 as two illustrative endpoints. The dataset tests 0.01–50%, flags fractions outside each repeatable excursion and includes the zero-host-coupling limit. [Switch experiment](https://doi.org/10.1039/C8RA07657J) · [Conversion curves](conversion.png)

| Absolute ΔR at 542 nm | Fraction of repeatable excursion | Director pitch | Illustrative guest molecules converted | Time / PSS half-time |
|---:|---:|---:|---:|---:|
| 5 points | 13.78% | 356.36 nm | 3.27–6.53% | 0.214 |
| 10 points | 16.23% | 357.52 nm | 3.85–7.70% | 0.256 |
| 20 points | 18.67% | 358.67 nm | 4.43–8.86% | 0.298 |

For the middle threshold, a one-way photon model at 530 nm and 15 mW/cm² gives 0.017–5.24 s and 0.26–79 mJ/cm² over the archived extinction/yield sensitivities. The separate reversible two-state time column uses −ln(1−u)/ln(2). Absolute half-time for a repeatable F7 PSS, absorbed excitation efficiency, heat and collective relaxation remain unknown. A finite dose in a cell never establishes open-film switching speed.

**Polar response.** C3-Azo has a different experimentally calibrated pathway. In 4 wt% DIO the dark cooling boundary is 66.2 °C; after irradiation, polar texture reappears on cooling at 53 °C. A linear interpolation of those two thermal endpoints puts the boundary at 60 °C after 47% of the assumed isomer excursion. At 45 °C the required shift exceeds the entire interpolated excursion, consistent with the published weak polar change. At 60 °C the experiment observed low remanent polarization and a more than tenfold decrease in dielectric permittivity, with restoration under 405 nm. An onset of crystallization near 40 °C challenges direct use at ambient temperature. The database records the conversion sweep. Absolute spontaneous polarization changes, optical birefringence and pitch cannot be extracted from these endpoints. For S-1-5 the optical calculation holds the microscopic tensor eigenvalues fixed and changes only their orientation in space. [Polar switching and thermal endpoints](https://doi.org/10.1002/anie.4556976)

**Bistability.** For f = am²/2 − m⁴/4 + m⁶/6, coexistence is at a=3/16 and metastability spans 0<a<1/4 at zero bias. At coexistence the scaled barrier is 1/96. Susceptibility and overdamped relaxation time per unit drag both scale as 1/f″. Fluctuation variance about a stable well scales as kBT/(Vf₀f″). A domain's barrier is Vf₀/96 and its activated escape time contains exp[Vf₀/(96kBT)]. This predicts the tradeoff between sensitivity, thermal variability, hysteresis and speed. An absolute F7 hysteresis width in kelvin, nucleation rate and stable ambient window require independently identified f₀, a(T), domain volume and damping. The parent F7 target phase near 21–29 °C leaves roughly 6 K to gain on each side. [F7 phase measurements](https://doi.org/10.1002/adma.75002)

## Angular light and exposed-film decisions

The angular calculation integrates polarized electric-dipole emission over the internal escape cone and applies Fresnel power transmission to air. For an isotropic source at n=1.55, 10.56% of generated photons exit this interface and 0.313% enter a 10° cap about normal. Half of the escaping power lies within 45.2° of normal. For 1 mW **absorbed** at 450 nm, 5% photon yield, 550 nm emission and zero path loss, that cap receives 0.128 µW. Multiply by absorbed fraction for incident-pump power and apply actual reabsorption/scattering. With S=0.5, rotating a population axis by 45° yields normalized angular TV 0.117 on the modeled grid. Identical axes give zero TV. This is a sensitivity to genuine axis motion; a measured way of independently selecting such axes in a wiped film is missing.

The previously archived conditional two-population pitch example under uniform spectrally differentiated drives gives s₂/s₁=0.0244 and TV=0.0270 after wavelength integration. Its three angle bins receive 0.0079, 0.0305 and 0.0400 µW per incident mW for the first pump. Equal excitation or equal escape patterns collapse the extra rank. One global pitch switch supplies one drive coordinate. RF, thermal, depth and waypoint fields require angular diversity that survives brightness normalization, noise and independent wipes.

For evidence-based prioritization, retain S-1-5 for measured pitch leverage, C3-Azo for polar compatibility, and BTA/TPA for collective handedness. Diarylethene supplies an independent HTP chemistry and motor 2 a visible-excitation comparator. The two molecular proxy leaders trade dipole and span. No ordering across missing F7 phase, transparency, hysteresis and angular objectives is justified. Supramolecular gel formation, precipitation or permanent residue would remove an open-film candidate from consideration.

The decisive unworn-coupon experiment is to measure molecular conversion, axial pitch and angularly resolved R/T simultaneously on untreated glass at matched temperature and thickness. Repeat with undoped F7, chiral controls, single-guest C3-Azo/S-1-5, matched BTA controls and T-F7-A05. Resolve SHG, switching charge, diffuse transmission, liquid retreat, residue and post-wipe recovery independently. Compare reversible glycol-terminated and nonreactive trisiloxane cyanobiphenyl modifiers separately before mixing. The archived 8 µm diffusion sensitivity gives 0.065–6.5 s reservoir replenishment for D=10⁻¹⁰–10⁻¹² m²/s. Surface anchoring and desorption can dominate that time. A measured signed slope linking conversion or aggregate handedness to **dielectric** pitch would advance the photonic liquid. Independent angular redistribution would advance the spatial material.
