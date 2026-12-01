"""Single-order requirements on an unworn coupon; no fitted material response."""
from math import pi, radians, sin, sqrt, tan
from pathlib import Path
import csv

def main():
    wave, relief, pupil = 546e-9, .014, .003
    aperture = pupil + 2*relief*tan(radians(3))
    omega = pi*radians(.5)**2  # one-degree diameter filled indicator
    area = pi*(pupil/2)**2
    out = Path(__file__).with_name("bounds.csv")
    with out.open("w") as f:
        w = csv.writer(f)
        w.writerow(["ambient_cd_m2","pupil_W","order_efficiency","index_amplitude","illuminated_width_mm"])
        for ambient in (100,1000,10000):
            power = .3*ambient*omega*area/680
            efficiency = power/(135e-6*.25)
            delta = wave*sqrt(efficiency)/(pi*8e-6)
            w.writerow([ambient,power,efficiency,delta,aperture*1000])
            assert 0 < efficiency < .1
    for angle in (-3,0,3):
        period=wave/(sin(radians(20))-sin(radians(angle)))
        print(f"{angle:+} deg: {period*1e6:.3f} um grating")
if __name__=="__main__":
    main()
