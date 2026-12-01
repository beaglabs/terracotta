# Exchange formats

Each workspace owns its solver and environment. The experiment declares workspace order. The `inputs` and `outputs` in each `workspace.json` are artifact kinds. The root CLI checks that each declared input has an upstream producer. The table defines the version 1 handoff for future solver implementations. The benchmark outputs the current reference format.

Each completed artifact directory contains a UTF-8 `manifest.json` with `schema_version`, `stage`, `artifact_kind`, the resolved experiment config, and `files` relative to that directory. Future producers also record tool and solver version, hashes of upstream artifacts, random seeds, parameters, evidence source, and units. JSON stores small tables and metadata. NPZ stores numerical grids and masks with named arrays, real or complex as appropriate, and without pickled objects. Use a separate manifest for each artifact kind.

| Artifact kind | Payload |
| --- | --- |
| `reference_metrics` | Scalar baseline metrics, pupil and focal-plane arrays, and the reconstruction plot. The SVG hash records the reference design. |
| `material_cards` | Material IDs, refractive index and extinction coefficient versus wavelength, optional emission spectra, mechanical properties, and uncertainty and provenance for each property. |
| `structure_maps` | Thickness, material fractions, local surface normals, grating vectors, or dielectric geometry on a named reference surface. Include deformation, mask, and sample time where applicable. |
| `periodic_response` | Complex reflection and transmission coefficients per diffraction order across wavelength, incident direction, polarization, and cell geometry. |
| `finite_response` | Complex fields or modal coefficients from finite patches, interface and defect geometries, plus power and convergence data. |
| `system_predictions` | Retinal intensity and sampling, incident-to-target throughput, field of view, eyebox, distortion, background transmission, and the source film and projector conditions. |
| `measurements` | Sample IDs, layer stack, fixture and calibration metadata, raw measured transmission and diffraction, geometry, uncertainty, and test conditions. Keep held-out samples identifiable. |
| `lens_calibration` | Rigid transforms, prescription and lens surface parameters, alignment coefficients, validity ranges, and held-out residuals. |
| `design_proposals` | Candidate parameters, objective values, constraints and the solver-validation state for each candidate. Feed validated candidates back into a new experiment configuration. |
| `runtime_measurements` | Frame timing, pose and projector alignment, display and stereo diagnostics, and the calibration used during the run. |

Use a right-handed coordinate frame with a documented origin and positive optical axis. In gridded outputs include axis values, axis order, spacing, coordinate frame, and orientation. Use explicit unit suffixes in field names. Prefer nm for wavelength, mm for system geometry, µm for microscopic geometry, radians for phase, and seconds for physical time. Label uncalibrated dynamics with dimensionless time. Optical solvers must record phase reference, polarization basis, diffraction-order indexing, power normalization, and output plane.
