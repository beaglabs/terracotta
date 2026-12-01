"""Reproducible native builds and executable identity checks for materials experiments."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SPHERE = ROOT / "workspaces/materials/sphere_fdtd.cpp"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(source, output, flags, inputs=()):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    version = subprocess.check_output([compiler, "--version"], text=True).strip()
    spec = dict(source=str(source), compiler=compiler, compiler_version=version,
                compiler_sha256=digest(compiler), platform=platform.platform(), flags=flags,
                inputs={str(p): digest(p) for p in [source, *inputs]})
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt = output.with_name(output.name + ".build.json")
    if receipt.exists() and output.exists():
        old = json.loads(receipt.read_text())
        if old["build_key"] == key and old["sha256"] == digest(output):
            return old
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        exe = Path(temp) / output.name
        subprocess.run([compiler, str(source), *flags, "-o", str(exe)], check=True)
        spec.update(build_key=key, sha256=digest(exe), executable=str(output.resolve()))
        exe.replace(output)
        log = Path(temp) / "receipt"
        log.write_text(json.dumps(spec, indent=2) + "\n")
        log.replace(receipt)
    return spec


def sphere_build(binary):
    binary = Path(binary).resolve()
    canonical = ROOT / "build/tools/sphere_fdtd"
    if binary == canonical:
        return build(SPHERE, binary, ["-O3", "-std=c++17"])
    receipt = binary.with_name(binary.name + ".build.json")
    info = json.loads(receipt.read_text()) if receipt.exists() else {}
    if info.get("sha256") != digest(binary) or info.get("inputs", {}).get(str(SPHERE)) != digest(SPHERE):
        raise ValueError(f"Unverified sphere solver {binary}. Use {canonical} for an automatic build.")
    return info


def python_receipt(sources):
    import sys
    import numpy
    import scipy
    return dict(python=sys.version,executable=sys.executable,executable_sha256=digest(sys.executable),
                numpy=numpy.__version__,scipy=scipy.__version__,
                sources={str(p):digest(p) for p in sources})


def native_receipt(binary):
    path=Path(binary).resolve()
    receipt=path.with_name(path.name+'.build.json')
    if receipt.exists():
        record=json.loads(receipt.read_text())
        if record['sha256']!=digest(path):
            raise ValueError(f"Native executable differs from its build receipt: {path}")
        return record
    return dict(executable=str(path),sha256=digest(path),compiler_version=None,
                flags=None,origin='Externally built binary; historical build receipt unavailable.')
