"""Check analytic Fresnel limits and recorded isolation artifacts."""

import json
from pathlib import Path

import numpy as np

from .filters import stack
from .study import absorb, limits, transmission_fresnel

HERE = Path(__file__).resolve().parent


def main():
    for angle in (0, 20, 38, 52):
        r = transmission_fresnel(angle)
        for i, p in enumerate(("s", "p")):
            t, rr = stack(np, 488.0, angle, 1.68, 495.0, 0, 0.0, p)
            assert np.isclose(rr, r[i]) and np.isclose(t + rr, 1.0)
    assert np.isclose(absorb(488, 0, 9), 0.985**2 * 1e-9)
    assert np.isclose(limits(488)["3600"]["screening_W"], 0.0002213, rtol=0.003)
    cpu = json.loads((HERE / "results_cpu.json").read_text())
    gpu = json.loads((HERE / "filters_mlx.json").read_text())
    assert cpu["thin_film"] == gpu["thin_film"]
    for c, g in zip(cpu["line_angle_tolerance"], gpu["line_angle_tolerance"]):
        assert np.allclose(c["t_quantiles"], g["t_quantiles"], atol=2e-4)
    assert len(cpu["ray_paths"]) == 4 and len(cpu["limits_488"]) == 8
    b = json.loads((HERE / "budget.json").read_text())["conditional_combinations"]
    for case in ("3mm_hybrid_8.9", "7mm_hybrid_8.9"):
        assert (
            b[case]["total_with_budgets_W"]
            >= b[case]["elastic_all_W"]
            >= b[case]["direct_W"]
        )
    print(
        "Fresnel, Beer–Lambert, 7 mm exposure limit, path accounting and CPU/Metal parity passed."
    )


if __name__ == "__main__":
    main()
