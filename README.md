# Terracotta

Terracotta is a digital twin for transparent holographic coatings applied as liquids to prescription or nonprescription eyeglasses. Terracotta’s commercialization objective is sparse navigation, shared waypoints and multispectral annotations produced through an essential optical response of a permanently liquid, exposed wipe on an ordinary unmodified lens. Removing the liquid must disable or materially degrade the display. [Phase XX](workspaces/liquid_display/liquid_centric/README.md) defines the architecture and coupon gates. The [Phase XIX dry HUD](workspaces/liquid_display/programmable/README.md) is a comparison benchmark only. Photorealistic avatars and depth-resolved imagery continue as a separate [long-term research track](workspaces/liquid_display/collective/README.md).

The historical default experiment follows the [particle-coating concept](assets/particle.svg) from application to a dried or cured display coating. The prefabricated Bayfol workflow supplies an optical reference. The original hydrated-film experiment remains available as a separate research track.

The [original film stack](assets/film-stack.svg) anchors the retrofit design. Its optical stack is a starting architecture. Individual experiments can compare a volume holographic optical film, a flexible metasurface, or optional quantum-dot modification.

## Start here

The root runner uses Python 3.10 or newer and the standard library. Planning works before installing any solver.

```sh
python3 twin.py plan
python3 twin.py --experiment experiments/retrofit-film.json plan
python3 twin.py --experiment experiments/liquid-film.json plan
python3 twin.py plan --json
```

Run the existing reference model with its own environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r workspaces/benchmark/requirements.txt
python twin.py benchmark
python -m unittest discover -s tests -v
```

Each run gets a new directory under `build/experiments/<experiment-id>/`, or under the parent chosen with `benchmark --out`. It contains a reconstruction plot, JSON metrics, NPZ numerical maps, and a manifest recording the experiment and SVG hash. The benchmark models a static transmission phase pattern at the pupil with synthetic refractive indices. It establishes a reference for image reconstruction and disorder sensitivity.

## Workspaces

Each workspace has its own toolchain, metadata, and input/output boundaries. The root runner validates the stage order without importing solver libraries. Native tools can use separate executables or environments, and Python workspaces can install their own requirements in isolation.

| Workspace | Toolchain and responsibility |
| --- | --- |
| [Benchmark](workspaces/benchmark/workspace.json) | NumPy, SciPy, and Matplotlib for the runnable scalar optical reference |
| [Materials](workspaces/materials/workspace.json) | Pymatgen and RDKit for screening constituents and recording material inputs |
| [Mechanics](workspaces/mechanics/workspace.json) | LAMMPS for assembly or deformation models, with film-scale geometry passed downstream |
| [S4](workspaces/s4/workspace.json) | RCWA for periodic gratings and angular, spectral, and polarization sweeps |
| [Meep](workspaces/meep/workspace.json) | FDTD for cross-checks and finite structures, interfaces, and defects |
| [Optics](workspaces/optics/workspace.json) | HCIPy, Diffractio, and SciPy for propagation from the projector through the film, lens, and pupil |
| [Lab](workspaces/lab/workspace.json) | Flat and curved coupon measurement, metadata, and uncertainty |
| [Calibration](workspaces/calibration/workspace.json) | Mitsuba 3 and SciPy for fitting geometry, prescription, and alignment |
| [Design](workspaces/design/workspace.json) | SciPy and PyTorch for inverse design and learned surrogates checked against the physical solvers |
| [Runtime](workspaces/runtime/workspace.json) | Native OpenXR and device SDKs for stereo rendering, tracking, and projector integration |

The benchmark is implemented. Each workspace declares its environment and the data it consumes and produces. [Exchange formats](contracts/README.md) define the interfaces and unit conventions.

The [S4 flat-film experiment](workspaces/s4/README.md) is runnable after building its native driver. It predicts first-order throughput and angular bandwidth with a TE Fourier-modal solver and uses native S4 for independent checks for the sourced [Bayfol HX200 card](experiments/bayfol-hx200-flat.json). The general periodic-response workspace remains planned.

The [ceiling projection experiment](workspaces/optics/README.md) consumes a completed flat-film run. It compares a tracked beam and a shared beam, with and without addressed shutters, for two virtual viewers.

The [flat-coupon validation workflow](workspaces/lab/README.md) prepares measurement sheets from the flat-film run and checks recorded Bayfol readings before the curved-coupon experiment.

## Experiments

- [Permanently liquid active display](workspaces/liquid_display/README.md) runs with `python3 twin.py active-liquid` and tests open-film stability, rim addressability and image formation.
- [Closed-loop FPGA liquid display](workspaces/liquid_display/control/README.md) runs with `python3 twin.py active-liquid-control` and evaluates angular optical rank, retinal rendering and removable-frame feedback.
- [Liquid coating](experiments/liquid-coating.json) is the default. Use [architecture discovery](workspaces/materials/ARCHITECTURES.md) for cross-family screening, vector optics, and projector comparisons. Run `python3 twin.py materials-discovery` for the [inverse materials study and experimental roadmap](workspaces/materials/DISCOVERY.md), `python3 twin.py photopolymer-blends` for the recorded photopolymer comparison, or `python3 twin.py liquid-screen` for the [seven-family numerical screen](workspaces/optics/README.md#seven-family-liquid-coating-screen). The [synthetic silica opal control](experiments/synthetic-silica-opal.json) also runs separately via `python3 twin.py silica-opal`.
- [Retrofit film](experiments/retrofit-film.json) is the prefabricated Bayfol reference. The Bayfol and ceiling CLI subcommands use its configuration by default.
- [Liquid film](experiments/liquid-film.json) compares uniform deposition, untemplated assembly, and template-guided assembly against optical controls in an artificial eye. Its proposed image gate tracks correlation, incident-to-target efficiency, and retention across independent runs.

The closed loop is **material inputs → structure → electromagnetic response → system predictions → coupon measurements → revised material and optical model**. The configurations establish the order of the first pass. Validated design proposals and measured updates become inputs to later runs.

### Phase III liquid domain discovery

Run `python3 twin.py liquid-domain-discovery` to screen emergent liquid textures and acoustic scanning using the existing frame-electronics model. The [Phase III study](workspaces/liquid_display/discovery/README.md) documents the candidate formulations, model assumptions, output artifacts and experimental roadmap.
