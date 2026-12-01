# Flat Bayfol HX200 transmission grating

The [experiment card](../../experiments/bayfol-hx200-flat.json) records the published material inputs and the assumed geometry. The modeled stack is air, slanted photopolymer, TAC, and air. The target is the minus-first transmitted order. At nominal 30° external incidence it exits normal to the stack. The model uses s polarization, zero extinction, and a parallel substrate. It reports power in the exit order before pupil clipping, imaging, or other system losses.

Build from the [S4 source revision used for this run](https://github.com/victorliu/S4/tree/7fd00a231610bff51f5c7de5f723e3956eab7453). The driver links directly to the S4 static library and needs a C/C++ toolchain and Make. macOS uses Accelerate. The Linux build path expects LAPACK and BLAS.

```sh
python3 -m pip install -r workspaces/s4/requirements.txt
bash workspaces/s4/build.sh /path/to/S4
python3 twin.py flat-grating
```

The TE Fourier-modal solver computes the primary sweep from the exact spatial Fourier coefficients of the sinusoidal permittivity in each depth slice. A scattering-matrix formulation keeps evanescent propagation stable through the thick substrate and at external grazing cutoffs. The experiment checks two resolutions and includes a zero-modulation control. The contiguous half-maximum width uses linear interpolation at the crossings. Reflections, including those from the TAC backing, are coherent.

The native S4 driver samples the index in lateral stripes and checks a subset of the primary sweep. Its CSV flags points with a power residual above 0.2% of incident power or an out-of-range target efficiency. The accepted comparisons and maximum difference appear in the summary. A grazing diffraction order at nominal incidence can make the S4 calculation ill-conditioned. The primary TE curve uses its own boundary matching at that point.

Each run exports an angular trace and plot, per-order powers and complex s-field coefficients, S4 cross-check data, and a provenance manifest. Its artifact kind is `flat_grating_sweep`, a single-wavelength, single-polarization subset of the planned general periodic response interface.
