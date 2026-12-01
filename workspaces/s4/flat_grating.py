"""Run and summarize the flat Bayfol S4 experiment."""

import argparse
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from .te_reference import solve_te
else:
    from te_reference import solve_te


def grating_vector(wavelength_um, index, incidence_deg, exit_deg):
    k0 = 2 * math.pi / wavelength_um

    def internal_wavevector(angle_deg):
        transverse = math.sin(math.radians(angle_deg))
        return k0 * transverse, k0 * math.sqrt(index**2 - transverse**2)

    kx_in, kz_in = internal_wavevector(incidence_deg)
    kx_out, kz_out = internal_wavevector(exit_deg)
    return kx_out - kx_in, kz_out - kz_in


def solve(binary, material, geometry, resolution, angles):
    wavelength = geometry["wavelength_nm"] / 1000
    kx, kz = grating_vector(wavelength, material["photopolymer_index"],
                            geometry["incident_angle_deg"], geometry["target_exit_angle_deg"])
    period = 2 * math.pi / abs(kx)
    settings = [
        wavelength, period, kz if kx < 0 else -kz,
        material["photopolymer_thickness_um"], material["photopolymer_index"],
        material["index_modulation"], material["substrate_thickness_um"],
        material["substrate_index"], resolution["orders"],
        resolution["depth_slices"], resolution["stripes"],
    ]
    text = " ".join(map(str, [*settings, *angles]))
    process = subprocess.run([str(binary)], input=text, text=True, check=True, capture_output=True)
    rows = [
        (float(angle), int(order), float(transmission), float(reflection))
        for angle, order, transmission, reflection in csv.reader(process.stdout.splitlines())
    ]
    grouped = {angle: {} for angle in angles}
    for angle, order, transmission, reflection in rows:
        if order in grouped[angle]:
            raise ValueError(f"duplicate order {order} at {angle}°")
        grouped[angle][order] = transmission, reflection

    target_order = -1 if kx < 0 else 1
    trace = []
    for angle in angles:
        orders = grouped[angle]
        trace.append({
            "angle_deg": angle,
            "target_transmission": orders[target_order][0],
            "zero_order_transmission": orders[0][0],
            "total_transmission": sum(flux[0] for flux in orders.values()),
            "total_reflection": sum(flux[1] for flux in orders.values()),
        })
    return rows, trace


def angular_bandwidth(trace, peak):
    half = trace[peak]["target_transmission"] / 2
    edges = []
    for direction in (-1, 1):
        inside = peak
        outside = inside + direction
        while 0 <= outside < len(trace):
            outer = trace[outside]
            if outer["target_transmission"] < half:
                inner = trace[inside]
                fraction = (half - inner["target_transmission"]) / (
                    outer["target_transmission"] - inner["target_transmission"])
                edges.append(inner["angle_deg"] + fraction * (outer["angle_deg"] - inner["angle_deg"]))
                break
            inside = outside
            outside += direction
    return edges[1] - edges[0] if len(edges) == 2 else None


def run(binary, card):
    material = card["material"]
    geometry = card["geometry"]
    sweep = card["sweep"]
    if geometry["polarization"] != "s" or material["absorption_assumed_zero"] is not True:
        raise ValueError("this driver requires s polarization and a lossless stack")
    start, stop, step = (Decimal(str(sweep[f"{key}_deg"])) for key in ("start", "stop", "step"))
    if not -90 < start < stop < 90 or step <= 0:
        raise ValueError("invalid incidence sweep")
    angles = [float(start + i * step) for i in range(int((stop - start) // step) + 1)]
    nominal = geometry["incident_angle_deg"]
    if nominal not in angles:
        raise ValueError("include the nominal incidence angle in the sweep")

    wavelength = geometry["wavelength_nm"] / 1000
    kx, kz = grating_vector(wavelength, material["photopolymer_index"], nominal,
                            geometry["target_exit_angle_deg"])
    _, coarse = solve_te(material, geometry, sweep["coarse"], angles, kx, kz)
    orders, fine = solve_te(material, geometry, sweep["fine"], angles, kx, kz)
    _, control = solve_te({**material, "index_modulation": 0}, geometry,
                          sweep["fine"], [nominal], kx, kz)
    balance = max(abs(row["total_transmission"] + row["total_reflection"] - 1)
                  for row in coarse + fine + control)
    delta = max(abs(a["target_transmission"] - b["target_transmission"])
                for a, b in zip(coarse, fine))
    if not math.isfinite(balance) or balance > 1e-8 or abs(control[0]["target_transmission"]) > 1e-8:
        raise ValueError("energy balance or uniform-film control failed")
    if not math.isfinite(delta) or delta > .005:
        raise ValueError(f"TE angular sweep failed resolution check: {delta:.4g}")

    # Keep S4 diagnostics separate from the TE result. S4 can be ill-conditioned
    # around external diffraction cutoffs and at some slab resonances.
    stride = max(1, len(angles) // 20)
    checks = sorted(set(angles[::stride]) | {nominal, angles[-1]})
    _, s4_trace = solve(binary, material, geometry, sweep["s4"], checks)
    by_angle = {row["angle_deg"]: row["target_transmission"] for row in fine}
    for row in s4_trace:
        row["energy_balance_error"] = abs(row["total_transmission"] + row["total_reflection"] - 1)
        row["te_target_transmission"] = by_angle[row["angle_deg"]]
        row["accepted_for_comparison"] = (
            row["energy_balance_error"] <= .002
            and 0 <= row["target_transmission"] <= 1
        )
    checked = [row for row in s4_trace if row["accepted_for_comparison"]]
    if not checked:
        raise ValueError("no S4 comparison point passed energy validation")

    peak = max(range(len(fine)), key=lambda i: fine[i]["target_transmission"])
    report = {
        "solver": "TE Fourier-modal solver with Stanford S4 cross-check",
        "s4_comparison": {
            "angles_tested": len(s4_trace),
            "angles_accepted": len(checked),
            "max_accepted_target_difference": max(
                abs(row["target_transmission"] - row["te_target_transmission"]) for row in checked
            ),
        },
        "field_amplitude_reference": "s electric field relative to unit incident field; phase at entrance and exit planes",
        "incident_power_reference": "power per unit cell in entrance air",
        "projected_period_um": 2 * math.pi / abs(kx),
        "volume_period_um": 2 * math.pi / math.hypot(kx, kz),
        "k_rad_per_um": [kx, 0, kz],
        "target_order": -1 if kx < 0 else 1,
        "nominal": fine[angles.index(nominal)],
        "sampled_peak": fine[peak],
        "angular_fwhm_deg": angular_bandwidth(fine, peak),
        "max_energy_balance_error": balance,
        "max_coarse_fine_target_difference": delta,
        "uniform_film_control": control[0],
    }
    return report, fine, orders, s4_trace


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def plot_sweep(path, trace, comparison, report):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    angles = [row["angle_deg"] for row in trace]
    axis.plot(angles, [100 * row["target_transmission"] for row in trace],
              label="Target order (−1)", color="#14685f", linewidth=2)
    axis.plot(angles, [100 * row["zero_order_transmission"] for row in trace],
              label="Undiffracted order", color="#696f7a", alpha=.8)
    accepted = [row for row in comparison if row["accepted_for_comparison"]]
    axis.scatter([row["angle_deg"] for row in accepted],
                 [100 * row["target_transmission"] for row in accepted],
                 s=14, color="#142f2c", label="Accepted S4 checks", zorder=3)
    axis.axvline(report["nominal"]["angle_deg"], color="#9b5a26",
                 linestyle="--", linewidth=1, label="Nominal incidence")
    axis.set(xlabel="Incidence angle in air (°)", ylabel="Incident power (%)",
             title="Bayfol HX200 flat transmission grating at 532 nm", ylim=(0, 100))
    axis.grid(alpha=.2)
    axis.legend(loc="best")
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        card = json.loads(args.card.read_text())
        report, trace, orders, s4_trace = run(args.binary.resolve(strict=True), card)
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".flat-grating-", dir=args.out) as temp:
            scratch = Path(temp)
            result = scratch / "results"
            result.mkdir()
            (result / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            write_csv(result / "angular-sweep.csv", trace[0], [row.values() for row in trace])
            write_csv(result / "order-powers.csv",
                      ["angle_deg", "order", "transmitted_fraction", "reflected_fraction",
                       "transmitted_e_real", "transmitted_e_imag", "reflected_e_real", "reflected_e_imag"],
                      orders)
            write_csv(result / "s4-cross-check.csv", s4_trace[0], [row.values() for row in s4_trace])
            plot_sweep(result / "angular-sweep.png", trace, s4_trace, report)
            manifest = {
                "schema_version": 1, "stage": "s4", "artifact_kind": "flat_grating_sweep",
                "experiment": card,
                "solver_binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                "files": ["summary.json", "angular-sweep.csv", "angular-sweep.png",
                          "order-powers.csv", "s4-cross-check.csv"],
            }
            (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            destination = args.out / scratch.name.removeprefix(".")
            result.rename(destination)
    except subprocess.CalledProcessError as error:
        parser.error(error.stderr.strip() or str(error))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
