"""The Spark ML pipeline, how it is validated and how it is scored."""

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import Evaluator
from pyspark.ml.feature import Imputer, SQLTransformer, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, RandomForestRegressor
from pyspark.sql import functions as F

from .features import METER_TYPES, WEATHER_COLUMNS

CATEGORIES = ["primary_use", "site_id"]
NUMERIC = [
    "square_feet",
    "floor_count",
    "volume",
    "building_age",
    "latent_y",
    "latent_s",
    "latent_r",
    "air_temperature",
    "wind_speed",
    "relative_humidity",
    "enthalpy",
    "month",
    "day_of_week",
    "is_weekend",
    "interval",
    "is_peak",
    *[f"has_{name}" for name in METER_TYPES.values()],
]

# Saturation vapour pressure (Magnus formula, hPa), then moist-air enthalpy (kJ/kg).
WEATHER_PHYSICS = """
    SELECT *,
        100 * vapour / saturation AS relative_humidity,
        1.006 * air_temperature + (0.622 * vapour / (sea_level_pressure - vapour))
            * (2501 + 1.805 * air_temperature) AS enthalpy,
        CAST(square_feet AS DOUBLE) * floor_count AS volume,
        year(date) - year_built AS building_age
    FROM (
        SELECT *,
            6.11 * exp(17.625 * dew_temperature / (243.04 + dew_temperature)) AS vapour,
            6.11 * exp(17.625 * air_temperature / (243.04 + air_temperature)) AS saturation
        FROM __THIS__
    )
"""


def build_pipeline(regressor):
    """Raw features in, energy out.

    The regressor learns log(1 + energy), because buildings differ by several orders of
    magnitude. The last stage converts back to energy.
    """
    regressor = regressor.copy()
    regressor.setParams(
        featuresCol="features", labelCol="log_energy", predictionCol="log_prediction"
    )
    indexed = [f"{name}_index" for name in CATEGORIES]
    return Pipeline(
        stages=[
            Imputer(inputCols=WEATHER_COLUMNS, outputCols=WEATHER_COLUMNS),
            SQLTransformer(statement=WEATHER_PHYSICS),
            StringIndexer(inputCols=CATEGORIES, outputCols=indexed, handleInvalid="keep"),
            VectorAssembler(inputCols=indexed + NUMERIC, outputCol="features"),
            regressor,
            SQLTransformer(
                statement="SELECT *, greatest(0D, expm1(log_prediction)) AS prediction "
                "FROM __THIS__"
            ),
        ]
    )


SETTINGS = {
    "random_forest": dict(numTrees=60, maxDepth=10, minInstancesPerNode=20, subsamplingRate=0.5),
    "gradient_boosting": dict(
        maxIter=60, maxDepth=6, stepSize=0.1, minInstancesPerNode=20, subsamplingRate=0.5
    ),
}


def make_regressor(name, **overrides):
    """Needs an active Spark session."""
    regressor = {"random_forest": RandomForestRegressor, "gradient_boosting": GBTRegressor}[name]
    return regressor(maxBins=64, seed=2025, **{**SETTINGS[name], **overrides})


class RMSLEEvaluator(Evaluator):
    """Root mean squared log error, for CrossValidator and for reporting.

    Negative predictions count as zero. Spark's log1p returns NULL at -1 and below and
    avg() skips NULLs, so without this a model's worst rows would go unscored.
    """

    def __init__(self, labelCol="energy", predictionCol="prediction"):
        super().__init__()
        self.labelCol = labelCol
        self.predictionCol = predictionCol

    def _evaluate(self, dataset):
        prediction = F.greatest(F.col(self.predictionCol), F.lit(0.0))
        error = F.log1p(prediction) - F.log1p(F.col(self.labelCol))
        return dataset.select(F.sqrt(F.avg(error * error))).first()[0]

    def isLargerBetter(self):
        return False


def cross_validate(features, name, folds=3):
    """Out-of-fold predictions, with every building kept inside a single fold.

    Splitting rows at random would put the same building, often the same day, on both
    sides and make the model look far better than it is on buildings it has never seen.
    """
    fold = F.pmod(F.hash("building_id"), F.lit(folds))
    predictions = None
    for held_out in range(folds):
        model = build_pipeline(make_regressor(name)).fit(features.filter(fold != held_out))
        part = model.transform(features.filter(fold == held_out)).select(*SCORED_COLUMNS)
        predictions = part if predictions is None else predictions.unionByName(part)
    return predictions


SCORED_COLUMNS = ["site_id", "building_id", "date", "interval", "energy", "prediction"]


def floor_area_baseline(train, test):
    """Median energy per square foot for the building's use, times its floor area."""
    rates = train.groupBy("primary_use").agg(
        F.percentile_approx(F.col("energy") / F.col("square_feet"), 0.5).alias("rate")
    )
    return (
        test.join(F.broadcast(rates), "primary_use")
        .withColumn("prediction", F.col("rate") * F.col("square_feet"))
        .select(*SCORED_COLUMNS)
    )


def site_days(predictions):
    return predictions.groupBy("site_id", "date").agg(
        F.sum("energy").alias("energy"), F.sum("prediction").alias("prediction")
    )


def fit_site_scale(predictions):
    """How much to scale summed predictions to match site totals.

    A model trained on logs aims near the middle of each building's range, not its mean,
    so adding many buildings up comes out low. This is the single factor that minimises
    absolute error over site days: the median of actual / predicted, weighted by size.
    """
    table = site_days(predictions).filter("prediction > 0").toPandas()
    table["ratio"] = table["energy"] / table["prediction"]
    table = table.sort_values("ratio")
    reached_half = table["prediction"].cumsum() >= table["prediction"].sum() / 2
    return float(table.loc[reached_half, "ratio"].iloc[0])


def score(predictions, site_scale=1.0):
    """Building-level error, and relative error on each site's daily total."""
    building = predictions.select(
        F.avg(F.abs(F.col("prediction") - F.col("energy"))),
        F.percentile_approx(F.abs(F.col("prediction") - F.col("energy")), 0.5),
    ).first()
    scaled = F.col("prediction") * site_scale
    site = (
        site_days(predictions)
        .select(F.sum(F.abs(scaled - F.col("energy"))) / F.sum("energy"))
        .first()
    )
    return {
        "rmsle": round(RMSLEEvaluator().evaluate(predictions), 3),
        "mean_absolute_error": round(building[0], 1),
        "median_absolute_error": round(building[1], 1),
        "site_day_error": round(site[0], 3),
    }
