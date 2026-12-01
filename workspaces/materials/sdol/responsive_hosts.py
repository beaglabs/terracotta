"""Fixed-recipe external-drive comparison, open slab and single-domain sensitivity."""
import json
import sys
import numpy as np
from scipy.constants import epsilon_0, mu_0
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from .guest_host import HERE, NM, K, GAMMA, axes, direct, edge


def profile(quadratic, tangent, normal, n=41):
    # Energy per area in microjoules/m², tilt from the surface normal.
    h = 1.75e-6
    dz = h / (n - 1)
    weight = np.full(n, dz)
    weight[[0, -1]] *= 0.5
    elastic = K / dz
    bottom, top = 5e-6, 10e-6

    def energy(b):
        s, c = np.sin(b), np.cos(b)
        diff = np.diff(b)
        bulk = -quadratic*s*s/2 - tangent*s - normal*c
        grad = weight*(-quadratic*s*c - tangent*c + normal*s)
        grad[:-1] -= elastic*diff
        grad[1:] += elastic*diff
        grad[0] -= bottom*s[0]*c[0]
        grad[-1] += top*s[-1]*c[-1]
        value = elastic*(diff@diff)/2 + weight@bulk + (bottom*c[0]**2 + top*s[-1]**2)/2
        return value*1e6, grad*1e6

    fits = [minimize(energy, np.linspace(start, start/2, n), jac=True,
                     method="L-BFGS-B", bounds=[(0,np.pi/2)]*n,
                     options={"ftol":1e-15,"gtol":1e-8,"maxiter":1800})
            for start in (0.05, 1.55)]
    best = min(fits, key=lambda fit: fit.fun)
    assert best.success, best.message
    b = best.x
    diag = weight*(-quadratic*np.cos(2*b)+tangent*np.sin(b)+normal*np.cos(b))
    diag += 2*elastic
    diag[[0,-1]] -= elastic
    diag[0] -= bottom*np.cos(2*b[0])
    diag[-1] += top*np.cos(2*b[-1])
    eig = eigh_tridiagonal(diag/weight, -elastic/np.sqrt(weight[:-1]*weight[1:]),
                           select="i",select_range=(0,0),eigvals_only=True)[0]
    return dict(mean_sin2=float(weight@np.sin(b)**2/h), tilt_deg=np.degrees(b).tolist(),
                local_tau_s_at_E7_viscosity=float(GAMMA/eig) if eig>0 else None)


def run():
    field = edge(4000)["field_V_m"][2]
    states = {}
    for name, eps, m, B, E, field_normal in [
        ("off",14.1,0,0,0,False), ("rail_E7",14.1,0,0,field,False),
        ("rail_DF_low",3.3,0,0,field,False), ("E7_coil",14.1,0,.005,0,False),
        *[(f"mag_{m}_{b}_{direction}",14.1,m,b,0,direction=="normal")
          for m in (50,200) for b in (0,.001,.005) for direction in ("normal","tangent")],
        ("mag_combined",14.1,200,.005,field,False)]:
        # Thin wide film, normal demagnetizing factor nearly unity. Locked M and n.
        mag_quad = 1e-6*B**2/mu_0 * (-1 if field_normal else 1)
        q = epsilon_0*eps*E**2 + mu_0*m**2 + mag_quad
        states[name] = profile(q,0 if field_normal else m*B,m*B if field_normal else 0)
    for name in ["off","mag_200_0.005_tangent"]:
        q,t = (0,0) if name=="off" else (mu_0*200**2 + 1e-6*.005**2/mu_0,1.)
        assert abs(states[name]["mean_sin2"]-profile(q,t,0,81)["mean_sin2"]) < .002
    import mlx.core as mx
    p = np.array([s["mean_sin2"] for s in states.values()])[:,None]
    for key, recipe in [("AQ1",(1.5,0)),("paired",(.75,.75))]:
        a = axes(recipe,1.75)
        d = mx.array(a[:,1]-a[:,0])
        perp = mx.array(a[:,0])
        spectra = np.array(.458*(mx.exp(-perp)+mx.exp(-perp-mx.array(p)*d)))
        assert np.max(abs(spectra-direct(a,p)))<2e-7
        for row, state in zip(spectra,states.values()):
            state[key]=row.tolist()
    return dict(wavelength_nm=NM.tolist(),rail=edge(4000),states=states)

if __name__=="__main__":
    with threadpool_limits(1):
        (HERE/"responsive_hosts.json").write_text(json.dumps(run(),indent=1))
