"""Live dashboard: expected against metered energy for every site.

Run with ``building-energy dashboard``. It reads the Parquet files the stream writes and
refreshes itself while new days arrive.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

EXPECTED, METERED = "#f47230", "#257de0"
DIVERGING = [[0, "#257de0"], [0.5, "#efefef"], [1, "#ec4647"]]
REFRESH_SECONDS = 5
GRID_COLUMNS = 3


def read_parquet(folder):
    """Read whatever the stream has finished writing."""
    files = [path for path in Path(folder).glob("*.parquet") if path.stat().st_size]
    return pd.concat(map(pd.read_parquet, files), ignore_index=True) if files else None


@st.cache_data(show_spinner="Loading meter readings")
def metered_by_site(data_dir):
    """Actual energy per site and calendar day."""
    data = Path(data_dir)
    meters = pd.read_csv(
        data / "new_meters.csv",
        usecols=["building_id", "meter_type", "ts", "value"],
        dtype={"meter_type": "category"},
        parse_dates=["ts"],
    )
    meters = meters.groupby(["building_id", "meter_type", "ts"], observed=True)["value"].mean()
    meters = meters.reset_index()
    sites = pd.read_csv(data / "new_building_information.csv", usecols=["building_id", "site_id"])
    meters = meters.merge(sites, on="building_id")
    meters["date"] = meters["ts"].dt.normalize()
    return meters.groupby(["site_id", "date"], as_index=False)["value"].sum()


def compare(site_daily, metered):
    """Line the two up on the real date, then take the gap as a share of metered energy."""
    site_daily = site_daily.assign(date=pd.to_datetime(site_daily["date"]))
    table = site_daily.merge(metered, on=["site_id", "date"]).rename(columns={"value": "metered"})
    table["gap"] = (table["expected_energy"] - table["metered"]) / table["metered"].where(
        table["metered"] > 0
    )
    return table.sort_values(["site_id", "date"])


def heatmap(table):
    grid = table.pivot(index="site_id", columns="date", values="gap") * 100
    figure = go.Figure(
        go.Heatmap(
            z=grid,
            x=grid.columns,
            y=[f"Site {site}" for site in grid.index],
            colorscale=DIVERGING,
            zmid=0,
            zmin=-100,
            zmax=100,
            ygap=2,
            colorbar=dict(title="Gap", ticksuffix="%", tickvals=[-100, -50, 0, 50, 100]),
            hovertemplate="%{y}<br>%{x|%d %b}<br>%{z:+.0f}%<extra></extra>",
        )
    )
    figure.update_layout(height=460, margin=dict(l=0, r=0, t=10, b=0))
    figure.update_yaxes(autorange="reversed")
    return figure


def site_grid(table, columns=GRID_COLUMNS):
    """One small chart per site, laid out in a grid. Each site keeps its own y scale."""
    sites = sorted(table["site_id"].unique())
    rows = -(-len(sites) // columns)
    figure = make_subplots(
        rows=rows,
        cols=columns,
        shared_xaxes=True,
        subplot_titles=[f"Site {site}" for site in sites],
        vertical_spacing=0.25 / rows,
        horizontal_spacing=0.06,
    )
    for number, site in enumerate(sites):
        row, col = divmod(number, columns)
        one = table[table["site_id"] == site]
        for column, label, color in [
            ("metered", "Metered", METERED),
            ("expected_energy", "Expected", EXPECTED),
        ]:
            figure.add_scatter(
                x=one["date"],
                y=one[column],
                name=label,
                legendgroup=label,
                showlegend=number == 0,
                line=dict(color=color, width=1.5),
                hovertemplate=f"%{{x|%d %b}}<br>{label}: %{{y:,.0f}}<extra>Site {site}</extra>",
                row=row + 1,
                col=col + 1,
            )
    figure.update_yaxes(rangemode="tozero")
    figure.update_xaxes(range=[table["date"].min(), table["date"].max()])
    figure.update_layout(
        height=220 * rows,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0),
    )
    return figure


@st.fragment(run_every=REFRESH_SECONDS)
def live(data_dir, stream_dir):
    site_daily = read_parquet(Path(stream_dir) / "site_daily")
    if site_daily is None:
        st.info("Waiting for the first full day of predictions.")
        return

    table = compare(site_daily, metered_by_site(data_dir))
    latest = table[table["date"] == table["date"].max()]
    expected, metered = latest["expected_energy"].sum(), latest["metered"].sum()

    first, second, third = st.columns(3)
    first.metric("Latest day", f"{table['date'].max():%d %b %Y}")
    second.metric("Expected energy", f"{expected:,.0f}")
    third.metric("Metered energy", f"{metered:,.0f}")

    st.subheader("Where expected and metered energy differ")
    st.caption("Red: expected more than was used. Blue: expected less. Capped at 100%.")
    st.plotly_chart(heatmap(table), key="heatmap")

    st.subheader("Every site over time")
    st.caption("Energy per day. Each chart has its own scale.")
    st.plotly_chart(site_grid(table), key="sites")

    with st.expander("Show the numbers"):
        st.dataframe(table, hide_index=True)


def main(data_dir="data", stream_dir="stream"):
    st.set_page_config(page_title="Building energy", layout="wide")
    st.title("Building energy forecast")
    live(data_dir, stream_dir)


if __name__ == "__main__":
    main(*sys.argv[1:])
