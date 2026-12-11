import unittest

import numpy as np

from src.forecast import persistence_rmse, ridge_forecast_rmse


class ForecastTests(unittest.TestCase):
    def test_ridge_fits_a_linear_series(self):
        series = [float(index) for index in range(40)]
        rmse = ridge_forecast_rmse(series, lag=2, lam=0.01)
        self.assertLess(rmse, 1.0)

    def test_persistence_is_zero_on_a_constant_series(self):
        self.assertAlmostEqual(persistence_rmse([3.0, 3.0, 3.0, 3.0]), 0.0)

    def test_ridge_returns_a_finite_error_on_a_noisy_ar_series(self):
        rng = np.random.default_rng(0)
        series = [10.0]
        for _ in range(60):
            series.append(0.7 * series[-1] + float(rng.normal()))
        rmse = ridge_forecast_rmse(series)
        self.assertTrue(np.isfinite(rmse))
        self.assertGreater(rmse, 0.0)


if __name__ == "__main__":
    unittest.main()
