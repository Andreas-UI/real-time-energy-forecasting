import math
from datetime import date

import pytest

from building_energy.model import RMSLEEvaluator, fit_site_scale

COLUMNS = "site_id INT, building_id INT, date DATE, energy DOUBLE, prediction DOUBLE"


def test_rmsle_counts_negative_predictions_as_zero(spark):
    df = spark.createDataFrame([(99.0, 99.0), (99.0, -500.0)], "energy DOUBLE, prediction DOUBLE")
    expected = math.sqrt(math.log(100) ** 2 / 2)
    assert RMSLEEvaluator().evaluate(df) == pytest.approx(expected)
    assert not RMSLEEvaluator().isLargerBetter()


def test_site_scale_is_the_weighted_median_ratio(spark):
    rows = [
        (1, 1, date(2022, 1, 1), 20.0, 10.0),
        (1, 1, date(2022, 1, 2), 22.0, 11.0),
        (2, 2, date(2022, 1, 1), 900.0, 1.0),  # one odd site must not dominate
    ]
    assert fit_site_scale(spark.createDataFrame(rows, COLUMNS)) == pytest.approx(2.0)
