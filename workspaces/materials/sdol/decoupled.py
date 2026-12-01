"""Conditional inverse envelopes for separate optical and magnetic constituents."""

import json
import sys
import numpy as np
from scipy.constants import epsilon_0, mu_0
from .screen import HERE, KT, WAVE, mie, stack

CENTER = 550e-9
DENSITIES = [5680, 3900, 5180, 980]


def coefficients(index, diameter, carrier):
    radius = diameter / 2
    scattering, absorption = mie(index / carrier, 2 * np.pi * carrier * radius / WAVE)
    return 3 * scattering / (4 * radius), 3 * absorption / (4 * radius)


def run(x, carrier):
    weights = np.loadtxt(
        HERE.parent / "inverse_optics/cie_d65_photopic_weights.csv", delimiter=","
    )
    weights = np.interp(WAVE * 1e9, *weights.T)
    weights /= weights.sum()
    h, phi = np.meshgrid(
        np.geomspace(0.1e-6, 50e-6, 90), np.geomspace(0.0002, 0.20, 100)
    )
    h, phi = h.ravel(), phi.ravel()
    clean = 1 / (
        1 / (1 - ((carrier - 1) / (carrier + 1)) ** 2)
        + 1 / (1 - ((carrier - 1.52) / (carrier + 1.52)) ** 2)
        + 1 / (1 - ((1.52 - 1) / (1.52 + 1)) ** 2)
        - 2
    )
    mag_index = np.interp(
        WAVE * 1e9, [370, 470, 520, 590, 660, 880], [2.45, 2.37, 2.35, 2.34, 2.36, 2.21]
    ) + 1j * np.interp(
        WAVE * 1e9,
        [370, 470, 520, 590, 660, 880],
        [0.108, 0.054, 0.083, 0.131, 0.137, 0.173],
    )
    mag_s, mag_a = coefficients(mag_index, 10e-9, carrier)
    # Trial green indices. Keep the optimistic lossless dielectric separate
    # from the magnetite absorption spectrum.
    rows = []
    threshold = {}
    for material, index in [("zirconia", 2.13), ("anatase", 2.45)]:
        optical_k = (index**2 - carrier**2) / (index**2 + 2 * carrier**2)
        for diameter_nm in (20, 35, 65, 120, 160):
            s, _ = coefficients(index, diameter_nm * 1e-9, carrier)
            for mag in (0.0, 0.0001, 0.0005, 0.001, 0.005):
                scattering = x.array(
                    (phi[:, None] * s + mag * mag_s) * h[:, None], dtype=x.float32
                )
                absorption = x.array(mag * h[:, None] * mag_a, dtype=x.float32)
                w = x.array(weights, dtype=x.float32)
                visible = np.asarray(clean * (x.exp(-absorption) @ w))
                clear_direct = np.asarray(clean * (x.exp(-absorption - scattering) @ w))
                haze = np.asarray(-x.expm1(-scattering) @ w)
                lifetime = 3 * 0.02205 * 0.04 / (980 * 9.81 * h * h)
                ok = (visible >= 0.90) & (haze <= 0.01) & (lifetime >= 86400)
                # The unweighted contrast is the largest allowed first Fourier
                # amplitude for any nonnegative concentration with this mean.
                base = 3 * carrier * optical_k * phi
                if not ok.any():
                    continue
                for corr_um in (0.25, 1, 5, 50):
                    corr = corr_um * 1e-6
                    # Exponential decay from the ordering surface.
                    coherent_depth = -corr * np.expm1(-h / corr)
                    ix = np.argmax(np.where(ok, base * coherent_depth, -1))
                    active = coherent_depth[ix]
                    required = np.arcsinh(1) * CENTER / (np.pi * base[ix] * active)
                    rows.append(
                        dict(
                            material=material,
                            carrier_index=carrier,
                            index=index,
                            diameter_nm=diameter_nm,
                            phi=float(phi[ix]),
                            mag_phi=mag,
                            h_um=float(h[ix] * 1e6),
                            correlation_um=corr_um,
                            coherent_path_um=float(active * 1e6),
                            haze_proxy=float(haze[ix]),
                            clear_total_upper=float(visible[ix]),
                            clear_direct=float(clear_direct[ix]),
                            required_order=float(required),
                            ideal_r550=float(
                                np.tanh(np.pi * base[ix] * active / CENTER) ** 2
                            ),
                            qualifying_grid_count=int(ok.sum()),
                        )
                    )
            threshold[f"{material}-{diameter_nm}"] = float(np.interp(CENTER, WAVE, s))
    return rows, threshold


def coupling():
    carrier = 1.46
    spacing = CENTER / (2 * carrier)

    def volume(d):
        return np.pi * d**3 / 6

    mag = 480e3

    def moment(grain_nm, field):
        v = volume(grain_nm * 1e-9)
        m = mag * v
        arg = m * field / KT
        return m * (1 / np.tanh(arg) - 1 / arg)

    prefactor = mu_0 / (2 * np.pi * spacing**3 * KT)
    magnetic = []
    for field in (0.02, 0.03, 0.05, 0.1):
        for grain in (10, 15, 20):
            m = moment(grain, field)
            count = np.sqrt(3 / prefactor) / m
            packed_nm = (count / 0.65) ** (1 / 3) * grain
            # Sphere in ferrofluid, displaced-fluid moment is optimistic.
            hole = 0.001 * m / volume(grain * 1e-9) * volume(160e-9)
            magnetic.append(
                dict(
                    B_mT=field * 1e3,
                    grain_nm=grain,
                    required_moment_Am2=np.sqrt(3 / prefactor),
                    solid_grains_per_node=count,
                    packed_core_nm=packed_nm,
                    hole_kT_at_0p1_vol_percent=prefactor * hole**2,
                    ferrofluid_phi_for_3kT=0.001 * np.sqrt(3 / (prefactor * hole**2)),
                )
            )
    # Ideal saturated monolayer cargo volume per magnetic node volume.
    # 2D random/disordered packing factor is a favorable design assumption.
    node = 70e-9
    cargo = 20e-9
    sites = 4 * 0.8 * ((node + cargo) / cargo) ** 2
    capacity = sites * (cargo / node) ** 3
    # Zero mean dielectric modes have no linear coupling to a uniform field.
    e = 1e6
    electrical = dict(
        E_V_m=e,
        energy_kT_at_unit_dielectric_anisotropy=0.5
        * epsilon_0
        * volume(35e-9)
        * e
        * e
        / KT,
        free_diffusion_t90_ms=2.303
        / (KT / (3 * np.pi * 0.02205 * cargo) * (2 * np.pi / spacing) ** 2)
        * 1e3,
    )
    return dict(
        spacing_nm=spacing * 1e9,
        magnetic=magnetic,
        ideal_cargo_sites_per_70nm_node=sites,
        ideal_cargo_volume_per_node=capacity,
        electrical=electrical,
    )


def main():
    name = sys.argv[1]
    if name == "mlx":
        import mlx.core as xp
    else:
        xp = np
    rows = []
    coeff = {}
    for index in (1.397, 1.46, 1.50):
        branch_rows, branch_coefficients = run(xp, index)
        rows.extend(branch_rows)
        coeff[str(index)] = branch_coefficients
    eligible = [r for r in rows if r["required_order"] <= 1]
    # Test one optical envelope with the baseline's independent Maxwell solver.
    trial = min(
        (
            r
            for r in rows
            if r["material"] == "zirconia"
            and r["carrier_index"] == 1.46
            and r["mag_phi"] == 0.0005
            and r["diameter_nm"] == 20
            and r["correlation_um"] == 50
        ),
        key=lambda r: r["required_order"],
    )
    h = trial["h_um"] * 1e-6
    tmm = stack(1.46, np.arcsinh(1) * CENTER / (np.pi * h), CENTER / (2 * 1.46), h)
    out = dict(
        rows=rows,
        scattering_per_fraction_m_inv=coeff,
        coupling=coupling(),
        conditional_optical_windows=len(eligible),
        independent_uniform_grating_R550=float(tmm[30]),
    )
    (HERE / f"decoupled_{name}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
