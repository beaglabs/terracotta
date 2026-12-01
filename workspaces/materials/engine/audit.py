import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    profile = json.loads(
        subprocess.check_output(
            ["system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json"]
        )
    )
    hw = profile["SPHardwareDataType"][0]
    gpu = profile["SPDisplaysDataType"][0]
    report = dict(
        chip=hw["chip_type"],
        cpu=hw["number_processors"],
        gpu_cores=gpu["sppci_cores"],
        memory=hw["physical_memory"],
        os=platform.mac_ver()[0],
        build=subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip(),
        results={},
    )
    for backend in ["cpu", "mlx", "mps", "jax"]:
        path = ROOT / ".metaljax/bin/python" if backend == "jax" else sys.executable
        try:
            proc = subprocess.run(
                [path, ROOT / "backend.py", backend],
                capture_output=True,
                text=True,
                timeout=100,
                env=dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0"),
            )
            if proc.returncode:
                raise ValueError((proc.stderr or proc.stdout)[-1700:])
            report["results"][backend] = next(
                json.loads(line)
                for line in proc.stdout.splitlines()
                if line.startswith("{")
            )
        except Exception as exc:
            report["results"][backend] = {"error": str(exc)}
    valid = {k: v["seconds"] for k, v in report["results"].items() if "seconds" in v}
    report["selected"] = min(valid, key=valid.get)
    report["force_engines"] = {}
    for name in ["Reference", "CPU", "OpenCL", "mlx-atomistic"]:
        python = ROOT / (
            ".metalmd/bin/python" if name == "mlx-atomistic" else ".chem/bin/python"
        )
        try:
            subprocess.run(
                [python, ROOT / "forcebench.py", name],
                capture_output=True,
                check=True,
                timeout=60,
            )
            report["force_engines"][name] = json.loads(
                (ROOT / ("force_" + name + ".json")).read_text()
            )
        except (subprocess.SubprocessError, OSError) as exc:
            report["force_engines"][name] = {"error": str(exc)}
    (ROOT / "hardware.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
