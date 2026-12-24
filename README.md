# kalman-filter-impl

A 1D Kalman filter - built entirely from scratch - fuses a
prediction of where a noisy system should be with a noisy
measurement of where it actually is, producing an estimate more
accurate than either source alone.

## Decisions worth knowing

- **Predict, then update**: `predict()` advances the estimate by a
  constant-velocity model and grows the uncertainty by
  `process_variance`; `update()` computes the Kalman gain and
  nudges the estimate toward the new measurement by exactly that
  much, shrinking the uncertainty since a consistent measurement
  always makes the filter more confident.
- **Why the gain is the whole idea**:
  `gain = variance / (variance + measurement_variance)` is a ratio
  between the two sources of uncertainty. A gain near 1 snaps the
  estimate almost entirely to the new measurement; a gain near 0
  barely moves it, trusting the model instead - one formula
  automatically interpolates between the two without being told
  which to prefer.

## Usage

```python
from kalman_filter_impl import KalmanFilter1D

kf = KalmanFilter1D(initial_estimate=20.0, initial_variance=4.0,
                     process_variance=0.01, measurement_variance=1.0)
smoothed = kf.step(noisy_sensor_reading)  # predict + update in one call
```

## Tests

`pytest` (7 tests, including a dedicated steady-state-lag test) plus
an end-to-end demo: a noisy-thermostat smoothing scenario, a
climbing-drone altitude-tracking scenario, and a contrast showing a
mistuned filter lagging far behind a properly tuned one.

- `test_too_small_a_process_variance_causes_steady_lag_behind_a_ramp`
  documents a real, expected limitation discovered while writing
  this project (see "Known limitations").

## Known limitations

- This is a **scalar** filter with no formal velocity state in its
  covariance - velocity is just the estimate's own change each
  step. Tracking a steadily moving target with `process_variance`
  sized for a near-constant signal causes a **persistent lag**, not
  extra noise: `process_variance` must be large enough to reflect
  the target's actual rate of change, or the filter will
  systematically trail behind it. A full position-velocity Kalman
  filter (a 2x2 state vector and covariance matrix) would track a
  constant-velocity target without this lag, at the cost of real
  matrix algebra instead of this project's scalar arithmetic.
