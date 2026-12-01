"""Prepare a flat Bayfol bench packet and assess recorded coupon measurements."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile


ANGLES = [25 + i / 4 for i in range(41)]
METADATA = (
    "coupon_id", "recording_id", "material_lot", "instrument_record",
    "visible_transmission_pct", "haze_pct",
)
ANGULAR = (
    "coupon_id", "incidence_deg", "incident_power_mw", "desired_order_power_mw",
    "zero_order_power_mw", "desired_exit_deg",
)
GATES = {
    "desired_efficiency_min": .60,
    "exit_angle_abs_max_deg": 1.0,
    "angular_fwhm_min_deg": 4.0,
    "peak_incidence_min_deg": 29.0,
    "peak_incidence_max_deg": 31.0,
    "visible_transmission_min_pct": 80.0,
    "haze_max_pct": 2.0,
    "independent_recordings_min": 2,
}


def read_csv(path, fields):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f"Unexpected columns in {path.name}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed rows in {path.name}")
    return rows


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def numeric(text, field):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


def crossing(x1, y1, x2, y2, level):
    return x1 + (x2 - x1) * (level - y1) / (y2 - y1)


def bandwidth(points, peak):
    half = points[peak][1] / 2
    bounds = []
    for direction in (-1, 1):
        inner = peak
        while 0 <= inner + direction < len(points):
            outer = inner + direction
            if points[outer][1] < half:
                bounds.append(crossing(*points[inner], *points[outer], half))
                break
            inner = outer
    return bounds[1] - bounds[0] if len(bounds) == 2 else None


def assess(coupons, angular, predicted):
    metadata = {row["coupon_id"].strip(): row for row in coupons}
    if "" in metadata or len(metadata) != len(coupons):
        raise ValueError("Coupon IDs must be present and unique")
    if any(row["coupon_id"] not in metadata for row in angular):
        raise ValueError("Every angular reading must identify a coupon in coupons.csv")

    outcomes = []
    for coupon_id, coupon in metadata.items():
        rows = [row for row in angular if row["coupon_id"] == coupon_id]
        if len(rows) != len(ANGLES) or sorted(
            numeric(row["incidence_deg"], "incidence_deg") for row in rows
        ) != ANGLES or any(
            not row[field].strip() for row in rows for field in ANGULAR[2:]
        ) or any(not coupon[field].strip() for field in METADATA[1:]):
            outcomes.append({"coupon_id": coupon_id, "status": "pending_readings"})
            continue

        measurements = []
        for row in sorted(rows, key=lambda row: float(row["incidence_deg"])):
            angle, incident, target, zero, exit_angle = (
                numeric(row[field], field) for field in ANGULAR[1:]
            )
            if incident <= 0 or min(target, zero) < 0 or max(target, zero) > incident:
                raise ValueError(f"Invalid measured power for {coupon_id} at {angle}°")
            measurements.append((angle, target / incident, zero / incident, exit_angle))

        curve = [(angle, efficiency) for angle, efficiency, _, _ in measurements]
        peak = max(range(len(curve)), key=lambda i: curve[i][1])
        half_width = bandwidth(curve, peak)
        _, desired, zero_order, exit_angle = measurements[ANGLES.index(30.0)]
        transmission = numeric(coupon["visible_transmission_pct"], "visible_transmission_pct")
        haze = numeric(coupon["haze_pct"], "haze_pct")
        if not all(0 <= value <= 100 for value in (transmission, haze)):
            raise ValueError(f"Transmission and haze must be percentages for {coupon_id}")
        checks = {
            "desired_efficiency": desired >= GATES["desired_efficiency_min"],
            "exit_angle": abs(exit_angle) <= GATES["exit_angle_abs_max_deg"],
            "angular_bandwidth": None if half_width is None else
            half_width >= GATES["angular_fwhm_min_deg"],
            "peak_incidence": GATES["peak_incidence_min_deg"] <= curve[peak][0]
            <= GATES["peak_incidence_max_deg"],
            "visible_transmission": transmission >= GATES["visible_transmission_min_pct"],
            "haze": haze <= GATES["haze_max_pct"],
        }
        predicted_values = [predicted[angle] for angle in ANGLES]
        outcomes.append({
            "coupon_id": coupon_id,
            "recording_id": coupon["recording_id"].strip(),
            "status": "fail" if False in checks.values() else
            "pending_bandwidth" if None in checks.values() else "pass",
            "checks": checks,
            "measured": {
                "desired_efficiency_at_30_deg": desired,
                "zero_order_at_30_deg": zero_order,
                "exit_angle_at_30_deg": exit_angle,
                "angular_fwhm_deg": half_width,
                "peak_incidence_deg": curve[peak][0],
                "peak_efficiency": curve[peak][1],
                "visible_transmission_pct": transmission,
                "haze_pct": haze,
            },
            "comparison": {
                "nominal_difference_fraction": desired - predicted[30],
                "sweep_rmse_fraction": math.sqrt(sum(
                    (measured - modeled)**2
                    for (_, measured), modeled in zip(curve, predicted_values)
                ) / len(curve)),
            },
        })
    passing = {row["recording_id"] for row in outcomes if row["status"] == "pass"}
    if any(row["status"] == "fail" for row in outcomes):
        status = "hold_failed_coupon"
    elif len(passing) >= GATES["independent_recordings_min"] and all(
        row["status"] == "pass" for row in outcomes
    ):
        status = "ready_for_curved_coupon"
    elif passing:
        status = "pending_repeat_validation"
    else:
        status = "pending_bench_validation"
    return {"status": status, "criteria": GATES, "coupons": outcomes,
            "passing_independent_recordings": len(passing)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--response", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, help="Directory with completed measurement CSVs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    try:
        model_manifest_path = args.response / "manifest.json"
        model_manifest = json.loads(model_manifest_path.read_text())
        geometry = model_manifest["experiment"]["geometry"]
        if model_manifest["artifact_kind"] != "flat_grating_sweep" or (
            geometry["wavelength_nm"], geometry["polarization"], geometry["incident_angle_deg"]
        ) != (532, "s", 30):
            raise ValueError("Expected a 532 nm s-polarized flat-grating run at 30°")
        model_trace_path = args.response / "angular-sweep.csv"
        with model_trace_path.open(newline="") as stream:
            model_trace = {float(row["angle_deg"]): float(row["target_transmission"])
                           for row in csv.DictReader(stream)}
        if any(angle not in model_trace for angle in ANGLES):
            raise ValueError("Model trace must contain the 25°–35° bench points")
        if args.measurements is None:
            coupons = [dict(zip(METADATA, ["C01", "", "", "", "", ""]))]
            angular = [dict(zip(ANGULAR, ["C01", angle, "", "", "", ""])) for angle in ANGLES]
        else:
            coupons = read_csv(args.measurements / "coupons.csv", METADATA)
            angular = read_csv(args.measurements / "angular-readings.csv", ANGULAR)

        report = assess(coupons, angular, model_trace)
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".bayfol-coupon-", dir=args.out) as tmp:
            root = Path(tmp)
            result = root / "results"
            result.mkdir()
            write_csv(result / "coupons.csv", METADATA, [row.values() for row in coupons])
            write_csv(result / "angular-readings.csv", ANGULAR, [row.values() for row in angular])
            write_csv(result / "model-bench-points.csv", ("incidence_deg", "target_transmission"),
                      [(angle, model_trace[angle]) for angle in ANGLES])
            (result / "assessment.json").write_text(json.dumps(report, indent=2) + "\n")
            manifest = {
                "schema_version": 1, "stage": "lab", "artifact_kind": "bayfol_coupon_validation",
                "status": report["status"],
                "flat_grating_response_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (model_manifest_path, model_trace_path)
                },
                "files": ["coupons.csv", "angular-readings.csv", "model-bench-points.csv",
                          "assessment.json"],
            }
            (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            destination = args.out / root.name.removeprefix(".")
            result.rename(destination)
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"{report['status']}: {destination}")


if __name__ == "__main__":
    main()
