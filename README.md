# Building energy forecasting with Spark and Kafka

Predicts how much energy buildings will use as live weather readings arrive, and shows grid operators where the forecast and the meters disagree.

The project covers the full path from raw data to a live dashboard: cleaning 20 million meter readings, training a model at scale, and running it on a stream.

**Main result:** tested on 449 buildings the model had never seen, its typical error is 36% lower than a floor-area rule of thumb. In a replay, it turned a full year of weather into 654,000 predictions in under 80 seconds on a small two-core machine.

| Area | Techniques | Tools |
|---|---|---|
| [1. Data engineering](#1-data-engineering) | Distributed joins and aggregations, data quality checks, feature engineering | PySpark |
| [2. Machine learning at scale](#2-machine-learning-at-scale) | Random forest, gradient boosting, grouped cross-validation, custom metric | Spark ML |
| [3. Real-time streaming](#3-real-time-streaming) | Event-time windows, watermarks, checkpoints, message queues | Spark Structured Streaming, Kafka |
| Visualisation and engineering | Live dashboard, command-line tool, automated tests | Streamlit, Plotly, pytest, GitHub Actions |

![Dashboard with a heatmap of the gap between expected and metered energy for 16 sites across a year, above a line chart for one site.](assets/dashboard.png)

## How it works

A model is trained once on historical data, then used on live weather. Both paths build features with the same code.

```mermaid
flowchart TB
    subgraph batch["Batch: learn from a year of history"]
        direction LR
        raw[("Meters, weather,<br/>buildings")] --> clean["Clean and combine<br/>PySpark"]
        clean --> train["Train and validate<br/>Spark ML"]
        train --> model[["Saved model"]]
    end

    subgraph live["Live: predict as weather arrives"]
        direction LR
        sensors["Weather feed<br/>Python producer"] --> kafka{{"Kafka"}}
        kafka --> stream["Apply the model<br/>Structured Streaming"]
        stream --> store[("Predictions<br/>and site totals")]
        store --> dash["Live dashboard<br/>Streamlit"]
    end

    batch -- "saved model" --> live
```

## The three areas

### 1. Data engineering

**Goal:** turn raw hourly readings into data a model can trust.

**What I did:** totalled four kinds of meter into 6-hour intervals, joined them with weather and building details, and checked the data for faults before training.

```mermaid
flowchart TB
    meters[("Meter readings<br/>13.8M rows, hourly")] --> dedupe["Average repeated hours"]
    dedupe --> total["Total all meters per building<br/>in 6-hour intervals"]
    total --> faulty["Drop faulty readings<br/>building 1099, site 0 before 21 May"]

    weather[("Weather<br/>hourly, 16 sites")] --> avg["Average per site<br/>in 6-hour intervals"]
    avg --> calendar["Add calendar features<br/>correct shifted weekdays"]
    weather --> peak["Find each site's<br/>peak months"]

    buildings[("Buildings<br/>size, use, age")] --> installed["Add installed meter types"]

    faulty --> join["Join on building, date and interval"]
    calendar --> join
    peak --> join
    installed --> join
    join --> table[("Training table<br/>1.38M rows")]
```

**Result:** four problems that would have misled a model, each shown in the [data exploration notebook](notebooks/data_exploration.ipynb):

- One building with a faulty steam meter made up 86% of all the energy in the training data.
- Every building at one site read almost zero electricity until 20 May.
- 28 February contained two days of readings.
- Weekdays were one day out in January and February.

### 2. Machine learning at scale

**Goal:** forecast energy for buildings the model has never seen.

**What I did:** compared a random forest with gradient-boosted trees, keeping each building entirely in training or entirely in validation so that nothing leaked between them. The winner was saved as one pipeline holding every step from missing weather values to the final prediction.

```mermaid
flowchart TB
    table[("Training table<br/>999 buildings")] --> folds["3-fold cross-validation<br/>each building stays in one fold"]
    folds --> rf["Random forest<br/>RMSLE 1.30"]
    folds --> gbt["Gradient boosting<br/>RMSLE 1.46"]
    rf --> best{"Lowest<br/>error?"}
    gbt --> best
    best -- "random forest" --> pipeline

    subgraph pipeline["Saved pipeline, trained on every row"]
        direction LR
        impute["Fill missing<br/>weather"] --> derive["Derive humidity,<br/>enthalpy, volume, age"]
        derive --> encode["Encode<br/>categories"]
        encode --> forest["Random forest<br/>on log energy"]
        forest --> back["Convert back<br/>to energy"]
    end

    pipeline --> test["Test on 449 unseen buildings<br/>RMSLE 1.27"]
```

**Result:** the random forest won. A building's size, site and installed meters matter far more than the weather.

### 3. Real-time streaming

**Goal:** make the same predictions live, as weather readings come in.

**What I did:** built a producer that replays weather sensors and a Spark job that averages each site's readings per interval, applies the model and publishes predictions and daily site totals. A dashboard compares them with the meters.

```mermaid
flowchart TB
    producer["Producer<br/>one day of weather per second"] --> t1{{"Kafka topic<br/>energy.weather"}}
    t1 --> window["Average per site in 6-hour windows<br/>accepts data up to 6 hours late"]
    static[("Buildings and<br/>peak months")] --> features
    window --> features["Build features"]
    features --> model[["Saved model"]]
    model --> parquet[("Predictions<br/>Parquet")]
    parquet --> daily["Add up per site and day"]
    daily --> site[("Site totals<br/>Parquet")]
    site --> dash["Streamlit dashboard"]
    actual[("Meter readings")] --> dash
    parquet --> t2{{"Kafka topic<br/>energy.predictions"}}
    daily --> t3{{"Kafka topic<br/>energy.site-daily"}}
```

**Result:** an automated test confirms that the live predictions match the batch ones. Late or out-of-order readings still land in the right interval, up to six hours late.

## Detailed results

623,353 test rows from 449 new buildings, lower is better:

| Model | RMSLE | Median error | Site-day error |
|---|---:|---:|---:|
| **Random forest** | **1.27** | **384** | **34%** |
| Floor-area baseline | 1.56 | 601 | 79% |

- **RMSLE** measures relative error, so small and large buildings count equally. An RMSLE of 1.27 is still large: forecasting a building from its description alone is hard.
- **Median error** is per building and 6-hour interval, in the meters' units.
- **Site-day error** compares each site's daily total with its meters. Totals are scaled by a factor learned from the training buildings.

In cross-validation on the training buildings, the random forest scored 1.30 and gradient boosting 1.46.

### Known limits

- **It misses some sites badly.** Site 6 is forecast at 5% of its metered energy and site 10 at 13%, while site 11 comes out at more than double.
- **It barely follows the seasons.** Forecasts for a site are much flatter through the year than its meters.
- **The next step** is to use a building's own recent readings, which would help with both.

## Setup

Requires Python 3.10 or later and Java 17 or 21. Training on the full dataset takes about 10 minutes and 5 GB of memory. On Windows, use WSL, because Spark needs extra Hadoop files to write there.

```bash
pip install -e .
```

### Data

The dataset is not included. Put these files in `data/`:

| File | Contents |
|---|---|
| `meters.csv`, `building_information.csv` | 1,000 training buildings |
| `new_meters.csv`, `new_building_information.csv` | 449 test buildings |
| `weather.csv` | Hourly weather for all 16 sites |

The data appears to be adapted from the [ASHRAE Great Energy Predictor III](https://www.kaggle.com/c/ashrae-energy-prediction) competition, which covers the same number of sites, almost the same number of buildings, and 2016, a leap year. This copy is dated 2022 and has three extra columns of unknown meaning (`latent_y`, `latent_s`, `latent_r`). Column names and types are in [`data.py`](src/building_energy/data.py).

## Usage

Train and test the model:

```bash
building-energy train
building-energy evaluate
```

Run the live pipeline with Kafka, using one terminal for each of the last three commands:

```bash
docker compose up -d
building-energy produce --kafka localhost:9092
building-energy stream --kafka localhost:9092
building-energy dashboard
```

To run it without Kafka, replace `--kafka localhost:9092` with `--folder feed` in both commands. The producer sends one day of weather per second, so a year takes about six minutes.

The automated tests and the results above use folder mode. The Kafka mode shares the same streaming code, but has not been tested end to end.

## Project layout

```
src/building_energy/
  data.py          loading, schemas, removal of faulty readings
  features.py      features shared by training and streaming
  model.py         Spark ML pipeline, validation and metrics
  train.py         training and evaluation jobs
  producer.py      replays weather as a live feed
  stream.py        live predictions and site totals
  dashboard.py     Streamlit dashboard
notebooks/         data exploration
results/           scores and feature importance
tests/             run with: pip install -e ".[dev]" && pytest
```

## AI assistance

ChatGPT was used for some early code, including the humidity and enthalpy formulas. Claude was used to write much of this package, including the data fixes, model training, tests, notebook and README.
