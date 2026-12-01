"""Conditional minimum-dose beam inversion for the fixed optical network."""

import json
import sys
import numpy as np
from .joint_inverse import HERE, EYES, optics, optical_transfer, render
from .joint_spectral import spectral_bands


def response(x, family, k, omega):
    # Dimensionless shapes only. No material receives an assumed absolute gain.
    u = 1 + (k * 0.10e-6) ** 2
    local = 1 / (1 + 1j * omega * 0.0004)
    director = 1 / (u + 1j * omega * 0.0004)
    if family == "polar":
        screening = (k * 1e-7) ** 2
        return (
            director
            / (1 + 10 * screening / (1 + screening))
            / (1 + 1j * omega * 0.0004)
        )
    if family == "association":
        return director / (1 + 1j * omega * 0.0003)
    if family == "lyotropic":
        return 1 / (u + 1j * omega / (1e-10 * x.maximum(k * k, 1)))
    if family == "hybrid":
        return local * (0.5 + 0.5 * director)
    return local


def run(x):
    archive = json.loads((HERE / "optical_writing_results.json").read_text())
    prev = json.loads((HERE / "joint_inverse_results.json").read_text())
    carriers, mats = optics(archive)
    output = []
    for nm, index in ((405, 1.68), (450, 1.66), (488, 1.65)):
        shift = prev["bands"][str(nm)]["geometry"]["common_sine_vector_shift"]
        states = optical_transfer(mats, carriers, shift, index, nm)
        t = spectral_bands(nm, "line_filter_requirement")[-1]
        for family in ("polar", "association", "lyotropic", "local", "hybrid"):
            for view, st in enumerate(states):
                w = st["w"]
                k = 2 * np.pi * np.linalg.norm(w["pair"][:, :2], axis=1)
                h = np.asarray(
                    response(
                        x,
                        family,
                        x.array(k.astype("float32")),
                        x.array((2 * np.pi * w["frequency"]).astype("float32")),
                    )
                )
                ids = st["ids"]
                demand = st["opd_needed"] / np.repeat(np.sqrt(t), 13) / abs(h[ids])
                base = demand.copy()
                collection = np.asarray(
                    [
                        np.exp(
                            -2
                            * np.sum(
                                (
                                    np.asarray(eye[:2])
                                    - eye[2] * np.tan(np.deg2rad(st["aims"]))
                                )
                                ** 2,
                                axis=-1,
                            )
                            / 0.013**2
                        ).ravel()
                        for eye in EYES
                    ]
                )
                for pupil in [-1, *range(len(EYES))]:
                    frame_eyes = EYES if pupil < 0 else [EYES[pupil]]
                    demand = (
                        base
                        if pupil < 0
                        else base * np.sqrt(collection.min(axis=0) / collection[pupil])
                    )
                    power = np.zeros_like(w["optical"])
                    phase = np.zeros_like(power)
                    for ref in np.unique(w["i"][ids]):
                        mask = w["i"][ids] == ref
                        tones = w["j"][ids[mask]]
                        norm = np.linalg.norm(demand[mask])
                        power[ref] = norm / 2
                        power[tones] = demand[mask] ** 2 / (2 * norm)
                        phase[tones] = -np.angle(h[ids[mask]])
                    threshold = power.sum()
                    power /= threshold
                    contrast = 2 * np.sqrt(power[w["i"]] * power[w["j"]])
                    opd = (
                        threshold
                        * h
                        * contrast
                        * np.exp(1j * (phase[w["j"]] - phase[w["i"]]))
                    )
                    np.testing.assert_allclose(
                        opd[ids].real,
                        demand * abs(h[ids]),
                        rtol=2e-6,
                    )
                    frames = []
                    for eye in frame_eyes:
                        metrics, _ = render(
                            w,
                            1e-5,
                            carriers,
                            abs(opd),
                            st["aims"],
                            st["target"] / t[:, None],
                            eye,
                        )
                        frames.append(
                            [
                                dict(
                                    marker_nW=0.51 * m["marker_nW"] * t[c],
                                    field_rms=m["relative_absolute_field_rms"],
                                    ghost=m["unwanted_to_intended"],
                                )
                                for c, m in enumerate(metrics)
                            ]
                        )
                    output.append(
                        dict(
                            nm=nm,
                            family=family,
                            view=view,
                            pupil=pupil,
                            required_uniform_response_nm=threshold * 1e9,
                            power=power.tolist(),
                            phase_rad=phase.tolist(),
                            frames=frames,
                        )
                    )
    return output


if __name__ == "__main__":
    backend = sys.argv[1]
    if backend == "mlx":
        import mlx.core as xp
    else:
        xp = np
    (HERE / ("collective_" + backend + ".json")).write_text(
        json.dumps(run(xp), indent=2)
    )
