#!/usr/bin/env bash
set -euo pipefail

source_dir="$(cd "${1:?usage: bash workspaces/s4/build.sh /path/to/S4}" && pwd)"
workspace_dir="$(cd "$(dirname "$0")" && pwd)"
output_dir="$workspace_dir/../../build/tools/s4"

make -C "$source_dir" -j "${S4_BUILD_JOBS:-4}" build/libS4.a
case "$(uname -s)" in
    Darwin) linear_algebra=(-framework Accelerate) ;;
    Linux) linear_algebra=(-llapack -lblas) ;;
    *) echo "This build script supports macOS and Linux." >&2; exit 1 ;;
esac

mkdir -p "$output_dir"
cd "$workspace_dir/../.."
python3 - "$source_dir" "$output_dir" "${linear_algebra[@]}" <<'PYBUILD'
import sys
from pathlib import Path
from workspaces.materials.solver_build import build, ROOT
source, output = map(Path, sys.argv[1:3])
archive = source / 'build/libS4.a'
build(ROOT/'workspaces/s4/flat_grating.cpp', output/'flat_grating',
      ['-std=c++11', '-O2', '-I'+str(source/'S4'),str(archive), *sys.argv[3:]],
      [source/'S4/S4.h', archive])
PYBUILD
