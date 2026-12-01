# Flat Bayfol coupon validation

The first lab article is a **recorded transmission grating** in flat Bayfol HX200 on its TAC backing. Use the [design card](../../experiments/bayfol-hx200-flat.json) for the grating and the 30° external incidence to normal exit geometry. Use a rigid flat fixture and a detector or artificial pupil. Record supplier lot, recording ID, fixture and detector identifiers, calibration and correction details, wavelength, polarization, angle convention, and reading uncertainty in a separate instrument record identified by the `instrument_record` column.

Prepare a packet from an existing flat-film run.

```sh
python3 twin.py flat-coupon --response PATH_TO_FLAT_GRATING_RUN
```

At the bench, fill in `angular-readings.csv` at every 0.25° setpoint from 25° through 35°. Reference both output power readings to incident power on the coupon. Use the same calibrated units for all three power readings, and record the desired order's signed exit angle from the fixture normal. In `coupons.csv`, record near-normal visible-light transmission and haze, both as percentages. Record the white-light weighting and measurement geometry in the instrument record. Enter measured readings in these two files. The model reference points are in a separate file.

Copy the angular rows under a new coupon ID when recording the second sample. Use a distinct recording ID for an independently recorded grating. Run the checker against the filled-in packet.

```sh
python3 twin.py flat-coupon --response PATH_TO_FLAT_GRATING_RUN --measurements PATH_TO_FILLED_PACKET
```

The report compares the measured nominal efficiency and full sweep to the model. It checks 60% minimum desired-order efficiency at 30° incidence, an exit angle within 1° of normal, at least 4° full width at half maximum with a peak between 29° and 31°, at least 80% near-normal visible transmission, and at most 2% haze. It reports zero-order power as a diagnostic. Half-maximum crossings are interpolated between samples. A sweep that does not bracket the peak at half maximum remains pending for bandwidth.

Two passing independent recordings open the curved-coupon gate. The assessment applies the engineering limits to the entered readings. Review uncertainty for borderline measurements before acting on a pass. The first curved test uses the same grating design on one representative prescription lens and measures the peak shift and power admitted by an artificial pupil.
