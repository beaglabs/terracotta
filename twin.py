"""Plan experiments and run available digital-twin workspaces."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent


def read_object(path):
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def load_experiment(path):
    experiment = read_object(path)
    if experiment["schema_version"] != 1:
        raise ValueError("expected experiment schema version 1")
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", experiment["id"]):
        raise ValueError("experiment ID must use lowercase letters, digits, and hyphens")
    asset = (path.parent / experiment["reference_asset"]).resolve(strict=True)
    catalog = {
        item.parent.name: read_object(item)
        for item in sorted((ROOT / "workspaces").glob("*/workspace.json"))
    }
    stages = experiment["stages"]
    if (not isinstance(stages, list) or not stages
            or not all(isinstance(stage, str) for stage in stages)
            or len(stages) != len(set(stages))):
        raise ValueError("stages must be a nonempty list of distinct workspace IDs")

    available = set()
    plan = []
    for name in stages:
        if name not in catalog:
            raise ValueError(f"unknown workspace {name!r}")
        stage = catalog[name]
        missing = set(stage["inputs"]) - available
        if missing:
            raise ValueError(f"{name} is missing upstream artifacts {sorted(missing)}")
        available.update(stage["outputs"])
        plan.append(stage)
    return experiment, asset, plan


def run_benchmark(experiment, asset, output_root):
    benchmark = experiment["benchmark"]
    options = {
        "grid": "--grid", "iterations": "--iterations", "seed": "--seed",
        "vacancy": "--vacancy", "figure_error_nm": "--figure-error-nm", "trials": "--trials",
    }
    arguments = []
    for key, flag in options.items():
        arguments.extend([flag, str(benchmark[key])])

    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".benchmark-", dir=output_root) as temp:
        scratch = Path(temp)
        result = scratch / "results"
        subprocess.run(
            [sys.executable, str(ROOT / "workspaces/benchmark/film_twin.py"),
             "--out", str(result), *arguments],
            check=True, stdout=subprocess.DEVNULL,
        )
        manifest = {
            "schema_version": 1,
            "stage": "benchmark",
            "artifact_kind": "reference_metrics",
            "experiment": experiment,
            "reference_asset_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
            "files": ["metrics.json", "maps.npz", "reconstruction.png"],
        }
        (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        destination = output_root / scratch.name.removeprefix(".")
        result.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", type=Path,
        help="path to an experiment JSON file",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    plan_command = commands.add_parser("plan", help="validate and list experiment stages")
    plan_command.add_argument("--json", action="store_true", help="print machine-readable plan")
    benchmark = commands.add_parser("benchmark", help="run the scalar reference workspace")
    benchmark.add_argument("--out", type=Path, help="parent directory for the benchmark run")
    grating = commands.add_parser("flat-grating", help="run the native S4 flat-film sweep")
    grating.add_argument("--out", type=Path, help="parent directory for the S4 run")
    grating.add_argument("--binary", type=Path, default=ROOT / "build/tools/s4/flat_grating")
    ceiling = commands.add_parser("ceiling-hybrid", help="run the two-viewer ceiling projection model")
    ceiling.add_argument("--response", type=Path, required=True, help="flat-grating run directory")
    ceiling.add_argument("--out", type=Path, help="parent directory for the ceiling run")
    curved = commands.add_parser("curved-bayfol", help="propagate the curved prescription-lens model")
    curved.add_argument("--response", type=Path, required=True, help="flat-grating run directory")
    curved.add_argument("--cross-check-hcipy", action="store_true")
    curved.add_argument("--out", type=Path, help="parent directory for the curved-lens run")
    coupon = commands.add_parser("flat-coupon", help="prepare or assess a flat Bayfol coupon")
    coupon.add_argument("--response", type=Path, required=True, help="flat-grating run directory")
    coupon.add_argument("--measurements", type=Path, help="directory containing filled bench CSVs")
    coupon.add_argument("--out", type=Path, help="parent directory for the validation packet")
    opal = commands.add_parser("silica-opal", help="screen a dried synthetic silica opal")
    opal.add_argument("--out", type=Path, help="parent directory for the opal screen")
    mixture = commands.add_parser("opal-mixture", help="sweep opal loading and pore filling")
    mixture.add_argument("--out", type=Path, help="parent directory for the mixture screen")
    blends = commands.add_parser("photopolymer-blends", help="compare plain and silica-loaded photopolymer")
    blends.add_argument("--out", type=Path, help="parent directory for the blend screen")
    expansion = commands.add_parser("pupil-expansion", help="evaluate 2D eyebox and field of view")
    expansion.add_argument("--out", type=Path, help="parent directory for the pupil expansion run")
    rebalance = commands.add_parser("pupil-rebalance", help="optimize the power split across pupil copies")
    rebalance.add_argument("--out", type=Path, help="parent directory for the power allocation run")
    geometry = commands.add_parser("pupil-geometry", help="screen equal-power pupil spacing and footprint shapes")
    geometry.add_argument("--out", type=Path)
    silica = commands.add_parser("silica-steering", help="screen self-assembled silica ridge geometries")
    silica.add_argument("--out", type=Path)
    discovery = commands.add_parser("materials-discovery", help="search formulations from generated structures")
    discovery.add_argument("--out", type=Path)
    active = commands.add_parser("active-liquid", help="evaluate an exposed, permanently liquid display")
    active.add_argument("--out",type=Path)
    closed = commands.add_parser("active-liquid-control", help="simulate FPGA feedback for the liquid display")
    closed.add_argument("--out",type=Path)
    phase_three = commands.add_parser("liquid-domain-discovery",
                                      help="screen emergent liquid domains and acoustic scanning")
    phase_three.add_argument("--out", type=Path)
    reflective = commands.add_parser("reflective-clc", help="benchmark Kim 2018 and evaluate a curved reflective eyeglass system")
    reflective.add_argument("--out",type=Path)
    architectures = commands.add_parser("architecture-discovery", help="screen emergent colloidal and collective films")
    architectures.add_argument("--out", type=Path)
    architectures.add_argument("--s4-source", type=Path, required=True)
    architectures.add_argument("--s4-archive", type=Path, required=True)
    architectures.add_argument("--blas", type=Path, required=True)
    crystal = commands.add_parser("curved-liquid-crystal", help="screen a liquid-crystal steering grating on a curved lens")
    crystal.add_argument("--out", type=Path, help="parent directory for the steering screen")
    liquid = commands.add_parser("liquid-screen", help="screen all seven liquid-coating families")
    liquid.add_argument("--out", type=Path, help="parent directory for the liquid-coating run")
    args = parser.parse_args()

    try:
        if args.experiment is None:
            reference_commands = {"flat-grating", "flat-coupon", "curved-bayfol", "ceiling-hybrid"}
            default = "retrofit-film" if args.command in reference_commands else "liquid-coating"
            args.experiment = ROOT / "experiments" / f"{default}.json"
        experiment, asset, plan = load_experiment(args.experiment)
        if args.command == "plan":
            if args.json:
                print(json.dumps({"experiment": experiment, "workspaces": plan}, indent=2))
            else:
                print(f"{experiment['id']} · {experiment['first_milestone']}")
                for stage in plan:
                    print(f"{stage['id']:12} {stage['status']:9} {', '.join(stage['tools'])}")
                for index, milestone in enumerate(experiment["roadmap"], 1):
                    print(f"{index}. {milestone}")
            return

        output = args.out or ROOT / "build/experiments" / experiment["id"]
        if args.command == "liquid-domain-discovery":
            subprocess.run([sys.executable, "-m", "workspaces.liquid_display.discovery.run",
                            "--out", str(output.resolve())], cwd=ROOT, check=True)
            return
        if args.command == "active-liquid-control":
            subprocess.run([sys.executable, "-m", "workspaces.liquid_display.control.run",
                            "--out", str(output.resolve())], cwd=ROOT, check=True)
            return
        if args.command == "active-liquid":
            subprocess.run([sys.executable,"-m","workspaces.liquid_display.run","--out",str(output.resolve())],cwd=ROOT,check=True)
            return
        if args.command == "reflective-clc":
            subprocess.run([sys.executable,"-m","workspaces.optics.reflective_system","--out",str(output.resolve())],cwd=ROOT,check=True)
            return
        if args.command == "architecture-discovery":
            from workspaces.materials.architecture_study import run
            run(output, args.s4_source.resolve(), args.s4_archive.resolve(), args.blas.resolve())
            return
        if args.command == "materials-discovery":
            from workspaces.materials.discovery import run
            from workspaces.materials.interfacial import study
            from workspaces.materials.interfacial_wave import validate
            dest = run(read_object(args.experiment.parent / experiment["materials_discovery_card"]), output)
            study(dest,read_object(args.experiment.parent / experiment["interfacial_discovery_card"]))
            validate(dest)
            from workspaces.materials.discovery_report import summarize
            summarize(dest)
            from workspaces.materials.cholesteric import screen as cholesteric_screen
            from workspaces.materials.bandwidth import evaluate as bandwidth_sweep
            (dest/"cholesteric.json").write_text(json.dumps(cholesteric_screen(),indent=2)+"\n")
            bandwidth_sweep(dest)
            from workspaces.materials.solver_build import python_receipt
            sources=list((ROOT/'workspaces/materials').glob('*.py'))+[
                ROOT/'workspaces/s4/te_reference.py',ROOT/'twin.py',
                args.experiment.parent/experiment['materials_discovery_card'],
                args.experiment.parent/experiment['interfacial_discovery_card']]
            (dest/'manifest.json').write_text(json.dumps(python_receipt(sources),indent=2)+'\n')
            subprocess.run([sys.executable,"-m","workspaces.materials.validate_baseline",str(dest.resolve())],
                           cwd=ROOT,check=True)
            return
        if args.command in {"pupil-expansion", "pupil-rebalance", "pupil-geometry", "curved-liquid-crystal", "silica-steering"}:
            card_key = ("curved_liquid_crystal_card" if args.command in {"curved-liquid-crystal", "silica-steering"}
                        else "pupil_expansion_card")
            if card_key not in experiment:
                parser.error(f"the experiment does not include a card for {args.command}")
            card = args.experiment.resolve().parent / experiment[card_key]
            module = args.command.replace("-", "_")
            result = subprocess.run(
                [sys.executable, "-m", f"workspaces.optics.{module}",
                 "--card", str(card), "--out", str(output.resolve())],
                cwd=ROOT, check=False,
            )
            raise SystemExit(result.returncode)

        if args.command == "photopolymer-blends":
            if "photopolymer_blends_card" not in experiment:
                parser.error("the experiment does not include a photopolymer blend screen")
            card = args.experiment.resolve().parent / experiment["photopolymer_blends_card"]
            result = subprocess.run(
                [sys.executable, "-m", "workspaces.optics.photopolymer_blends",
                 "--card", str(card), "--out", str(output.resolve())],
                cwd=ROOT, check=False,
            )
            raise SystemExit(result.returncode)

        if args.command == "opal-mixture":
            if "opal_mixture_card" not in experiment:
                parser.error("the experiment does not include a silica opal mixture screen")
            card = args.experiment.resolve().parent / experiment["opal_mixture_card"]
            result = subprocess.run(
                [sys.executable, "-m", "workspaces.optics.opal_mixture",
                 "--card", str(card), "--out", str(output.resolve())],
                cwd=ROOT, check=False,
            )
            raise SystemExit(result.returncode)

        if args.command == "liquid-screen":
            if "screen_card" not in experiment:
                parser.error("the experiment does not include a liquid-coating screen")
            inputs = args.experiment.resolve().parent
            result = subprocess.run(
                [sys.executable, "-m", "workspaces.optics.liquid_screen",
                 "--card", str(inputs / experiment["screen_card"]),
                 "--opal-card", str(inputs / "synthetic-silica-opal.json"),
                 "--bayfol-card", str(inputs / experiment["prefabricated_reference_card"]),
                 "--out", str(output.resolve())],
                cwd=ROOT, check=False,
            )
            raise SystemExit(result.returncode)

        if args.command == "silica-opal":
            candidates = experiment.get("candidates", {}).get("colloidal_photonic_crystals", {})
            card_name = "synthetic-silica-opal.json"
            if card_name not in candidates.get("candidate_cards", []):
                parser.error("the experiment does not include the synthetic silica opal candidate")
            card = args.experiment.resolve().parent / card_name
            result = subprocess.run(
                [sys.executable, str(ROOT / "workspaces/optics/silica_opal.py"),
                 "--card", str(card), "--out", str(output)],
                check=False,
            )
            raise SystemExit(result.returncode)

        if args.command == "curved-bayfol":
            if "curved_bayfol_card" not in experiment:
                parser.error("the experiment has no curved Bayfol card")
            card = args.experiment.resolve().parent / experiment["curved_bayfol_card"]
            options = ["--cross-check-hcipy"] if args.cross_check_hcipy else []
            result = subprocess.run(
                [sys.executable, "-m", "workspaces.optics.curved_bayfol",
                 "--card", str(card), "--response", str(args.response.resolve()),
                 "--out", str(output.resolve()), *options],
                cwd=ROOT, check=False,
            )
            raise SystemExit(result.returncode)

        if args.command == "flat-coupon":
            if "flat_grating_card" not in experiment:
                parser.error("the experiment has no flat grating card")
            options = ["--measurements", str(args.measurements)] if args.measurements else []
            result = subprocess.run(
                [sys.executable, str(ROOT / "workspaces/lab/bayfol_coupon.py"),
                 "--response", str(args.response), "--out", str(output), *options],
                check=False,
            )
            raise SystemExit(result.returncode)

        if args.command == "ceiling-hybrid":
            if "ceiling_hybrid_card" not in experiment:
                parser.error("the experiment has no ceiling hybrid card")
            card = args.experiment.resolve().parent / experiment["ceiling_hybrid_card"]
            result = subprocess.run(
                [sys.executable, "-m", "workspaces.optics.ceiling_hybrid",
                 "--card", str(card), "--response", str(args.response.resolve()),
                 "--out", str(output.resolve())],
                cwd=ROOT, check=False,
            )
            raise SystemExit(result.returncode)

        if args.command == "flat-grating":
            if "flat_grating_card" not in experiment:
                parser.error("the experiment has no flat grating card")
            if not args.binary.is_file():
                parser.error("S4 driver missing; see workspaces/s4/README.md for build steps")
            card = args.experiment.resolve().parent / experiment["flat_grating_card"]
            result = subprocess.run(
                [sys.executable, str(ROOT / "workspaces/s4/flat_grating.py"),
                 "--card", str(card), "--binary", str(args.binary), "--out", str(output)],
                check=False,
            )
            raise SystemExit(result.returncode)

        if not any(stage["id"] == "benchmark" and stage["status"] == "runnable" for stage in plan):
            parser.error("the experiment has no runnable benchmark")
        destination = run_benchmark(experiment, asset, output.resolve())
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
