"""Run both Phase III branches without overwriting the baseline experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from xml.sax.saxutils import escape

import matplotlib
from threadpoolctl import threadpool_limits

from .distributed import run_distributed

ROOT = Path(__file__).resolve().parents[3]
BASELINE = ROOT/"workspaces/liquid_display/control/RESULTS.md"
CONCEPTS = {
    "cellulose-tactoid": (
        "Cellulose nanocrystal tactoids", "AC rim electrodes",
        "CNC-rich chiral domains in aqueous continuous phase",
        "Map orientation, pitch and diffraction after each wipe"),
    "chromonic-tactoid": (
        "Chromonic supramolecular tactoids", "AC rim electrodes",
        "DSCG stacks partition between nematic and isotropic phases",
        "Measure contrast and the complex field response"),
    "chiral-nematic": (
        "Chiral nematic microdroplets", "AC rim electrodes",
        "Chiral nematic droplets in an immiscible liquid",
        "Resolve Bragg reflection and angular redistribution separately"),
    "nematic-resonator": (
        "Liquid dielectric resonators", "AC rim electrodes",
        "LC-rich droplets can approach evanescent coupling distances",
        "Measure cavity Q, spacing and extraction under uniform illumination"),
    "graphene-oxide": (
        "Anisotropic nanosheet dispersion", "AC rim electrodes",
        "Aqueous graphene oxide with field-induced birefringence",
        "Measure angular modulation independently of specular birefringence"),
    "magnetic-colloid": (
        "Field-responsive colloidal domains", "Removable coil pair",
        "Superparamagnetic clusters in a continuous liquid",
        "Measure field-induced scattering, absorption and reversibility"),
}

BASELINES = [
    {"scenario": "uniform", "modes": 1, "criterion": "60 Hz integrated exposure"},
    {"scenario": "original rim", "modes": 3, "criterion": "relative singular cutoff"},
    {"scenario": "responsive colloid", "modes": 4, "criterion": "60 Hz integrated exposure"},
    {"scenario": "optimistic selective domains under stale calibration", "modes": 24,
     "criterion": "conservative stale calibration certificate"},
    {"scenario": "optimistic selective domains", "modes": 33, "criterion": "60 Hz integrated exposure"},
]


def diagram(path, concept):
    name, driver, film, measurement = map(escape, concept)
    path.write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 390"
role="img" aria-labelledby="title description">
<title id="title">{name}</title>
<desc id="description">A removable driver modulates the exposed liquid on an ordinary lens. A bench pupil measures the diffracted probe.</desc>
<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
<path d="M0 0L6 3L0 6Z" fill="#39596b"/></marker></defs>
<rect width="1000" height="390" fill="#f2f6f6"/>
<g font-family="system-ui,sans-serif" fill="#152831">
<text x="38" y="51" font-size="29" font-weight="650">{name}</text>
<g fill="#e0ebed" stroke="#a6b9bc">
<rect x="38" y="124" width="214" height="58" rx="7"/>
<rect x="38" y="211" width="214" height="58" rx="7"/>
<rect x="333" y="145" width="370" height="103" rx="7"/>
<rect x="775" y="161" width="185" height="72" rx="7"/>
</g>
<g font-size="18" text-anchor="middle">
<text x="145" y="160">External compute</text>
<text x="145" y="247">{driver}</text>
<text x="518" y="183">Exposed liquid on ordinary glass</text>
<text x="518" y="215" font-size="12.8">{film}</text>
<text x="867" y="189">3 mm pupil</text>
<text x="867" y="213" font-size="14">Retinal-plane camera</text>
<text x="518" y="88">Uniform optical probe</text>
</g>
<g stroke="#39596b" stroke-width="2.5" fill="none" marker-end="url(#arrow)">
<path d="M145 182V209"/><path d="M252 239h36v-42h43"/>
<path d="M518 100v43"/><path d="M704 197h69"/>
</g>
<path d="M38 307h922" stroke="#a6b9bc"/>
<text x="38" y="345" font-size="17">{measurement}</text>
</g>
</svg>
''', encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def optical_binding_screen():
    """Induced dipole energy scale under the uniform pump, before particle coupling."""
    from .material import KBT
    from .distributed import PROBE_W_M2
    import math

    host, particle = 1.33, 1.46
    contrast = (particle**2-host**2)/(particle**2+2*host**2)
    return dict(incident_w_m2=PROBE_W_M2, host_index=host, particle_index=particle,
                model="Rayleigh dipole energy scale without resonant field enhancement",
                samples=[dict(radius_nm=radius, size_parameter=2*math.pi*host*radius/532,
                              single_dipole_energy_over_kBT=(
                                  2*math.pi*host*(radius*1e-9)**3*contrast*PROBE_W_M2
                                  /(299792458*KBT))) for radius in (10, 20, 30)])


def run(parent):
    from .scan import run_scan

    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="liquid-domain-discovery-", dir=parent))
    source_dir = Path(__file__).resolve().parent
    dependencies = [*source_dir.glob("*.py"), ROOT/"twin.py",
                    source_dir.parent/"modes.py", source_dir.parent/"control/hardware.py",
                    source_dir.parent/"control/rank.py"]
    source = {str(path.relative_to(ROOT)): sha256(path) for path in sorted(dependencies)}
    matplotlib.use("Agg")
    with threadpool_limits(limits=1):
        run_distributed(output)
        run_scan(output)
    for name, concept in CONCEPTS.items():
        diagram(output/f"{name}.svg", concept)
    (output/"baselines.json").write_text(json.dumps(
        {"source": str(BASELINE.relative_to(ROOT)), "sha256": sha256(BASELINE), "results": BASELINES},
        indent=2)+"\n")
    (output/"optical-binding.json").write_text(json.dumps(optical_binding_screen(), indent=2)+"\n")
    if any(sha256(ROOT/name) != digest for name, digest in source.items()):
        raise RuntimeError("Phase III sources changed during execution")
    manifest = dict(schema_version=1, experiment="liquid-domain-discovery",
                    evidence="Literature-anchored screening assumptions and simulated outputs",
                    files={str(path.relative_to(output)): sha256(path)
                           for path in sorted(output.rglob("*")) if path.is_file()},
                    source=source)
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(run(parser.parse_args().out), flush=True)


if __name__ == "__main__":
    main()
