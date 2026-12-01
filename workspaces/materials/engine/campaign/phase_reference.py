"""Measured phase diagrams, material-disjoint checks, and uncertainty on held compositions."""

import json
import sqlite3
import numpy as np
from scipy.optimize import least_squares
from phase_service import DB, schema, HERE
from phase_sampling import SHAPES

ASC = "https://lirias.kuleuven.be/retrieve/38102d61-ead0-4683-af9b-a899e0b79e9c"
C1 = "https://doi.org/10.1038/s41467-024-50230-2"
BEND = "https://arxiv.org/pdf/2602.15687"
# Digitized symbol centers from Fig. 8 at 850x1100. 20 C = 98.7 px; ±0.4 C reading budget.
W = np.array([0, 0.118, 0.252, 0.326, 0.409, 0.5, 0.549, 0.741, 0.88, 1])
ASC_Y = np.array(
    [
        [201, 201],
        [228, 219.5],
        [258, 245.5],
        [283.5, 268],
        [298, 279],
        [327, 304.5],
        [342.5, 314],
        [409, 364],
        [482.5, 421],
        [530.5, 448],
    ]
)
OBS = 60 + (553.5 - ASC_Y) * 20 / 98.7


def equal_g(w, ratio):
    x = (w / 510) / (w / 510 + (1 - w) / 423)
    return (
        OBS[0]
        + (x[..., None] / (1 - x[..., None] + 1e-100)) * np.array(ratio) * OBS[-1]
    ) / (1 + (x[..., None] / (1 - x[..., None] + 1e-100)) * np.array(ratio))


def score(pred, truth):
    return np.abs(pred - truth).mean(axis=0).tolist()


def calorimetry():
    fit = np.array([1, 3, 5, 7])
    test = np.array([2, 4, 6, 8])

    def learn(idx, y):
        return least_squares(
            lambda s: (equal_g(W[idx], s) - y).ravel(), [0.8, 0.8], bounds=(0.1, 4)
        ).x

    ratio = learn(fit, OBS[fit])
    p = equal_g(W[test], ratio)
    linear = OBS[0] * (1 - W[test, None]) + OBS[-1] * W[test, None]
    # Training-composition jackknife and figure reading uncertainty, sensitivity envelope only.
    curves = []
    for leave in fit:
        subset = fit[fit != leave]
        for delta in [-0.4, 0, 0.4]:
            curves.append(equal_g(W[test], learn(subset, OBS[subset] + delta)))
    extw = np.array([0.5, 0.6, 0.7, 0.9, 1.0])
    # Open triangles/squares in the same figure, originally Chen et al. Exclude ambiguous .4 intersection.
    exty = np.array([[344, 335], [375, 346], [402, 374], [489, 416], [511.5, 436]])
    extobs = 60 + (553.5 - exty) * 20 / 98.7
    return dict(
        source=ASC,
        external_source="https://doi.org/10.1080/02678292.2022.2058101",
        columns=["NF/Nx", "Nx/N"],
        train_w=W[fit].tolist(),
        test_w=W[test].tolist(),
        measured_C=OBS.tolist(),
        all_w=W.tolist(),
        entropy_ratios=ratio.tolist(),
        predicted_C=p.tolist(),
        linear_weight_MAE_K=score(linear, OBS[test]),
        equal_g_MAE_K=score(p, OBS[test]),
        entropy_only_lower_MAE_K=score(equal_g(W[test], 0.68), OBS[test])[0],
        lower_entropy_sensitivity_K=[
            score(equal_g(W[test], s), OBS[test])[0] for s in (0.56, 0.80)
        ],
        sensitivity_min_C=np.min(curves, axis=0).tolist(),
        sensitivity_max_C=np.max(curves, axis=0).tolist(),
        external_w=extw.tolist(),
        external_measured_C=extobs.tolist(),
        external_MAE_K=score(equal_g(extw, ratio), extobs),
    )


def f7():
    # Establish both high-temperature boundaries from Gibb Fig. 5a in the DIO-rich region.
    # Keep 70 mol% F7 measurements out of both fits; no low-phase interpolation across a changed assignment.
    x = np.array([0.48, 0.60, 0.65, 0.71, 0.82, 1])
    y = np.array(
        [
            [97.6, 105.8],
            [90.5, 100.0],
            [87.6, 98.4],
            [85.2, 98.4],
            [81.5, 93.5],
            [67.5, 83.0],
        ]
    )
    test = 3
    mask = np.arange(len(x)) != test

    def estimate(x0, idx):
        return [float(np.polyval(np.polyfit(x[idx], col[idx], 2), x0)) for col in y.T]

    pred = estimate(0.70, mask)
    # Normalized bend constant after eliminating transverse order: K_eff = K0 - g^2/[a(T-T*)].
    # Figure 3 middle, log scale. Train warm points; predict near-transition points independently.
    temp = np.array([29.6, 30, 31, 32, 33, 34, 36, 38, 40, 44, 48, 52, 55])
    k = np.array(
        [0.19, 0.22, 0.37, 0.48, 0.59, 0.67, 0.76, 0.79, 0.82, 0.90, 1.00, 0.98, 1.00]
    )
    warm = temp >= 33

    def fit(idx):
        def resid(p):
            return p[0] - p[1] / (temp[idx] - p[2]) - k[idx]

        return least_squares(
            resid,
            [1.12, 3.4, 26.5],
            bounds=([0.7, 0, 0], [2, 100, temp[idx].min() - 0.01]),
        ).x

    def root(p):
        return p[2] + p[1] / p[0]

    par = fit(warm)
    held = ~warm
    predk = par[0] - par[1] / (temp[held] - par[2])
    roots = [root(fit(warm & (temp != t))) for t in temp[warm]]
    # Fig. 4b, independently scan withheld low-K points to test K_eff = K0 - A*dielectric strength.
    de = np.array([20.1, 20.95, 21.75, 22.8, 23.7, 24.5, 25.3, 26.2, 27.0, 28.2])
    kn = np.array([0.62, 0.57, 0.53, 0.46, 0.405, 0.365, 0.325, 0.245, 0.17, 0.125])
    use = de <= 25
    coeff = np.polyfit(de[use], kn[use], 1)
    return dict(
        sources=[C1, BEND],
        reference_mole_DIO=0.70,
        equivalent_DIO_wt_pct=100 * 0.70 * 510.43 / (0.70 * 510.43 + 0.30 * 670.524),
        training_mole_DIO=x[mask].tolist(),
        Gibb_digitized_C=y.tolist(),
        all_mole_DIO=x.tolist(),
        held_x=float(x[test]),
        held_prediction_C=estimate(x[test], mask),
        held_observed_C=y[test].tolist(),
        F7_upper_pred_C=pred,
        F7_upper_measured_C=[88.8, 99.4],
        upper_absolute_error_K=np.abs(np.array(pred) - [88.8, 99.4]).tolist(),
        F7_twistbend_measured_C=[20.9, 29.5],
        bend_temperatures_C=temp.tolist(),
        bend_observed=k.tolist(),
        bend_warm_min_C=33,
        bend_fit_parameters=par.tolist(),
        bend_instability_C=root(par),
        bend_jackknife_range_C=[min(roots), max(roots)],
        bend_cold_MAE=float(np.mean(abs(predk - k[held]))),
        constant_cold_MAE=float(np.mean(abs(k[warm].mean() - k[held]))),
        delta_epsilon=de.tolist(),
        paired_K_ratio=kn.tolist(),
        dielectric_bend_slope=float(coeff[0]),
        dielectric_bend_held_MAE=float(
            np.mean(abs(np.polyval(coeff, de[~use]) - kn[~use]))
        ),
        lower_transition_prediction=None,
    )


def comparators(db):
    pitch = lambda c: 1 / (c * np.mean(1 / (np.array([2.0, 3.2]) * [460.0, 290.0])))
    k33 = 0.3e-12
    anis = 1.4
    field = 1.1e6
    p = 2 * np.pi * np.sqrt(k33 / (8.8541878128e-12 * anis)) / field
    out = {}
    for a, b in [("DIO", "DIO"), ("DIO", "C1"), ("C1", "C1")]:
        rows = db.execute(
            "select rep,cosine,energy_kcal from rb_trans_contacts where a=? and b=? order by rep,bin",
            (a, b),
        ).fetchall()
        if len(rows) != 32:
            continue
        js = []
        for rep in range(4):
            u, e = np.array([(u, e) for r, u, e in rows if r == rep]).T
            js.append(
                float(
                    np.linalg.lstsq(
                        np.array([np.ones_like(u), -u, -0.5 * (3 * u * u - 1)]).T,
                        e,
                        rcond=None,
                    )[0][1]
                )
            )
        out[a + "/" + b] = js
    return dict(
        KPA_source="https://doi.org/10.1002/adfm.202413674",
        KPA_held_pitch_nm=pitch(2.5),
        KPA_observed_nm=380,
        other_host_FNLC919_observed_nm=370,
        KPA_P_measured_C_m2=0.044,
        KPA_cooling_I_NF_C=47,
        M1_source="https://doi.org/10.1002/adma.201500340",
        M1_measured_peak_nm=632,
        pure_CB7CB_to_M1_peak_sensitivity_nm=(p * 1e9 * np.array([1.5, 1.7])).tolist(),
        heliconical_DCM_LD688_source="https://doi.org/10.1073/pnas.1612212113",
        DCM_interval=[21, 64],
        LD688_interval=[29.5, 62.8],
        RM734_source="https://doi.org/10.1073/pnas.2002290117",
        RM734_saturation_from_11D_C_m2=11 * 3.33564e-30 / (0.540e-27),
        RM734_measured_saturation_C_m2=0.06,
        contact_J_kcal_by_pose=out,
        isotropic_box_edges_nm={
            str(n): (np.array(box) * (0.540 ** (1 / 3))).tolist()
            for n, box in SHAPES.items()
            if n > 8
        },
        axial_pitch_from_F7_projected_spacing=None,
    )


def main():
    with sqlite3.connect(DB, timeout=90) as db:
        schema(db)
        result = dict(ASC=calorimetry(), F7=f7(), references=comparators(db))
        for key, rec in result.items():
            db.execute(
                "insert or replace into ph_evidence values(?,?)",
                ("reference-v1/" + key, json.dumps(rec)),
            )
    (HERE / "phase_reference.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
