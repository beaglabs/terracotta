# Terracotta magnetic multispectral filtering liquid

The final research selection is 97.85 wt% E7, 0.75 wt% AQ1, 0.75 wt% AQ3 and 0.65 wt% dry DBSA-functionalized BaFe₁₁.₅Sc₀.₅O₁₉ platelets. Percentages refer to final weighed ingredients, including surface ligand in the platelet mass. AQ1 is 1,4-bis[(4-n-butylphenyl)amino]anthracene-9,10-dione. AQ3 is 1,4-bis[(4-n-butylbenzoyl)amino]anthracene-9,10-dione. DBSA is dodecylbenzenesulfonic acid. The reference platelet geometry is approximately 70 nm lateral diameter and 5 nm thickness. The envisaged implementation is an exposed removable coating on untreated glass, controlled by an external magnetic field and illuminated by ambient light.

## Programmable response

[Machine-readable spectra](final_magnetic_spectra.csv) give nominal unpolarized, normal-incidence, aperture-center transmission at 5 nm intervals from 420 through 695 nm. Seven distinct equilibrium commands cover field off and 2.5 or 5 mT at 0°, 45° or 90° from the glass normal. The numerical path is 1.75 µm. The model uses measured guest order in E7, solution-derived extinction scales, transferred ferrite extinction and finite magnetic coupling. The 200 A/m case assumes 5 and 10 µJ/m² competing glass and air anchoring. Changing field magnitude and inclination adjusts the relative depths of broad absorption bands. [Full sensitivity calculations](magnetic_extinction.json)

At 5 mT, rotation from normal to tangential moves 505 nm transmission from 86.60% to 87.13% and 655 nm from 84.91% to 82.48%. Across the modeled 150–200 A/m and 0.65–1.5 times reference coupling cases, the swings are +0.39 to +0.54 and −1.76 to −2.49 percentage points. These are model sensitivities. Strong pinning or loss of magnetic order could suppress repeatable modulation entirely.

## Actuation and stability

One external coil pair controls amplitude. Two independently current-driven orthogonal coil pairs or a rotatable magnet control inclination. At the center of the reference 30 mm radius, 100-turn-per-coil Helmholtz pair, 1 and 5 mT require about 0.33 and 1.67 A, dissipating about 0.14 and 3.5 W in copper. Local E7-viscosity relaxation estimates span 57 ms near the 5 mT tangential state, 132 ms off and 1.11 s near the normal state. These exclude domain hysteresis and whole-film settling.

The final blend has no measured exposed-film lifetime, phase range, cycle repeatability or reapplication tolerance. Surface coverage and core magnetization per weighed gram, dye solubility and polarized extinction in the mixed suspension, glass and air anchoring, domain recovery and thickness distribution after wiping dominate uncertainty. For a 40 mm vertical surface and 1.75 µm path, a simple drainage model requires about 0.022 Pa s shear viscosity for a 24 h residence scale. Wetting, edge collection and dewetting can change actual residence.

## Selection basis

The AQ1-only magnetic alternative strengthens red modulation to about 4.35 percentage points in the comparable dye-absorption calculation, while the paired formulation also increases blue-green transmission. Experimental guest order and undyed magnetic-host coupling support the paired architecture. No investigated host or particle replacement has demonstrated a broader programmable spectrum, more repeatable exposed operation or greater field-driven modulation in this complete formulation. [Dye measurements](https://doi.org/10.1080/02678292.2017.1333639) · [Magnetic E7 measurements](https://arxiv.org/pdf/1803.04898) · [Ferrite extinction](https://www.nature.com/articles/srep11395)
