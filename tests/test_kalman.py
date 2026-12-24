import random
import statistics

from kalman_filter_impl import KalmanFilter1D


class TestConvergenceOnAConstant:
    def test_converges_close_to_the_true_value_despite_noise(self):
        rng = random.Random(0)
        true_value = 50.0
        kf = KalmanFilter1D(initial_estimate=0.0, initial_variance=1.0,
                             process_variance=1e-4, measurement_variance=4.0)
        measurements = [true_value + rng.gauss(0, 2.0) for _ in range(200)]
        estimates = [kf.step(m) for m in measurements]

        assert abs(estimates[-1] - true_value) < 1.0

    def test_the_estimate_is_smoother_than_the_raw_noisy_measurements(self):
        rng = random.Random(0)
        true_value = 50.0
        kf = KalmanFilter1D(initial_estimate=0.0, initial_variance=1.0,
                             process_variance=1e-4, measurement_variance=4.0)
        measurements = [true_value + rng.gauss(0, 2.0) for _ in range(200)]
        estimates = [kf.step(m) for m in measurements]

        assert statistics.pstdev(estimates[-50:]) < statistics.pstdev(measurements[-50:])

    def test_it_locks_onto_a_noiseless_constant_measurement_almost_immediately(self):
        kf = KalmanFilter1D(initial_estimate=0.0, initial_variance=1.0,
                             process_variance=0.0, measurement_variance=0.0001)
        estimate = None
        for _ in range(5):
            estimate = kf.step(42.0)
        assert abs(estimate - 42.0) < 1e-3


class TestVarianceBehavior:
    def test_variance_shrinks_as_consistent_measurements_arrive(self):
        rng = random.Random(0)
        kf = KalmanFilter1D(initial_estimate=0.0, initial_variance=100.0,
                             process_variance=1e-4, measurement_variance=4.0)
        measurements = [50.0 + rng.gauss(0, 2.0) for _ in range(200)]
        variances = []
        for m in measurements:
            kf.step(m)
            variances.append(kf.variance)

        assert variances[-1] < variances[0]

    def test_variance_reaches_a_steady_state_rather_than_shrinking_forever(self):
        rng = random.Random(0)
        kf = KalmanFilter1D(initial_estimate=0.0, initial_variance=100.0,
                             process_variance=1e-4, measurement_variance=4.0)
        measurements = [50.0 + rng.gauss(0, 2.0) for _ in range(200)]
        variances = []
        for m in measurements:
            kf.step(m)
            variances.append(kf.variance)

        assert abs(variances[-1] - variances[-10]) < 0.01


class TestTrackingAMovingTarget:
    def test_tracks_a_constant_velocity_target_reasonably_well(self):
        rng = random.Random(1)
        kf = KalmanFilter1D(initial_estimate=0.0, initial_variance=1.0,
                             process_variance=2.0, measurement_variance=1.0)
        true_positions = [i * 2.0 for i in range(100)]
        tracked = [kf.step(p + rng.gauss(0, 1.0)) for p in true_positions]

        late_errors = [abs(tracked[i] - true_positions[i]) for i in range(70, 100)]
        assert sum(late_errors) / len(late_errors) < 5.0

    def test_too_small_a_process_variance_causes_steady_lag_behind_a_ramp(self):
        """A genuine, documented limitation: this is a scalar filter
        with no formal velocity state in its covariance, so tracking
        a steadily moving target with process_variance sized for a
        near-constant signal causes a persistent lag, not noise -
        the estimate always trails the true position by roughly the
        same amount once it reaches steady state."""
        rng = random.Random(1)
        kf = KalmanFilter1D(initial_estimate=0.0, initial_variance=1.0,
                             process_variance=0.01, measurement_variance=1.0)
        true_positions = [i * 2.0 for i in range(100)]
        tracked = [kf.step(p + rng.gauss(0, 1.0)) for p in true_positions]

        late_errors = [abs(tracked[i] - true_positions[i]) for i in range(70, 100)]
        avg_late_error = sum(late_errors) / len(late_errors)
        assert avg_late_error > 5.0  # confirms the lag, rather than noise, is the dominant error
