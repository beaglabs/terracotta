"""Single matched carrier: scalar phase-screen control and decay experiment."""
import csv
from pathlib import Path
import numpy as np
from scipy.special import j1

def main():
    wavelength, thickness, read_w = 546e-9, 8e-6, 135e-6
    period = wavelength / np.sin(np.deg2rad(20))
    periods, samples = 3000, 48000
    phase = 2*np.pi*periods*np.arange(samples)/samples
    # A periodic integer-width window isolates discrete orders at their zeros.
    target = .3*1000*np.pi*np.deg2rad(.5)**2*np.pi*.0015**2/680
    out = Path(__file__).with_name("fixed_order.csv")
    with out.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["condition","initial_dn","assumed_tau_ms","delay_ms","order_fraction_of_incident_read","collected_nW","power_budget_met"])
        for case, dn, read in [("dry",0,True),("read only",0,True),("write only",.00015,False),
                                ("weak wet",.00005,True),("threshold wet",.00010214346,True),
                                ("margin wet",.00015,True),("removed",0,True)]:
            for delay in (0,1,5,10,20):
                modulation = 2*np.pi*thickness*dn*np.exp(-delay/15)/wavelength
                field = float(read)*np.exp(1j*(phase+modulation*np.cos(phase)))
                spectrum = abs(np.fft.fft(field)/samples)**2
                # Incident read at +1 carrier; negative first order exits at normal.
                eff = spectrum[0]
                assert np.isclose(spectrum.sum(),float(read),atol=1e-12)
                assert np.isclose(eff,float(read)*j1(modulation)**2,atol=1e-12)
                watts = eff*read_w*.25
                writer.writerow([case,dn,15,delay,eff,watts*1e9,watts>=target])
    print(f"Period {period*1e6:.4f} um; width {period*periods*1000:.4f} mm; target {target*1e9:.4f} nW")
if __name__ == "__main__":
    main()
