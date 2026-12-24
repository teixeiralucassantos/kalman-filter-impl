"""A 1D Kalman filter - built from scratch - fuses a prediction of
where a noisy system should be with a noisy measurement of where it
actually is, producing an estimate more accurate than either one
alone by weighing each according to how much it can be trusted.

## Predict, then update

Each step has two phases:

- **Predict**: the state estimate advances by whatever the process
  model says (`estimate += velocity`, here a constant-velocity
  model), and uncertainty grows by `process_variance` - the filter
  admits it knows a little less the moment before it sees new data.
- **Update**: a measurement arrives, and the filter computes the
  Kalman gain - how much to trust the new measurement relative to
  the current estimate's own uncertainty - then nudges the estimate
  toward the measurement by exactly that much, and *shrinks* its
  uncertainty, since a consistent measurement always makes the
  filter more confident, never less.

## Why the gain is the whole idea

`gain = estimate_variance / (estimate_variance + measurement_variance)`
is a ratio between the two sources of uncertainty. A gain near 1
means the estimate is far less trustworthy than the measurement, so
the filter snaps almost entirely to what it just measured; a gain
near 0 means the opposite, and the filter barely moves, trusting
its own prediction over a noisy sensor. This single formula is what
makes the filter automatically interpolate between "trust the
model" and "trust the sensor" without being told which to prefer.
"""

from __future__ import annotations

__all__ = ["KalmanFilter1D"]


class KalmanFilter1D:
    def __init__(self, initial_estimate: float, initial_variance: float,
                 process_variance: float, measurement_variance: float):
        self.estimate = initial_estimate
        self.variance = initial_variance
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.velocity = 0.0

    def predict(self) -> None:
        self.estimate += self.velocity
        self.variance += self.process_variance

    def update(self, measurement: float) -> float:
        gain = self.variance / (self.variance + self.measurement_variance)
        previous_estimate = self.estimate
        self.estimate += gain * (measurement - self.estimate)
        self.variance *= (1 - gain)

        self.velocity = self.estimate - previous_estimate
        return self.estimate

    def step(self, measurement: float) -> float:
        """Convenience: predict then update in one call."""
        self.predict()
        return self.update(measurement)
