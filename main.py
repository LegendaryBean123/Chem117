import sys
import pandas as pd
import plotly.express as px

CSV_FILE = "Book_1swqmispublicdata.csv"

csv = CSV_FILE
param = sys.argv[1] if len(sys.argv) > 1 else "TEMPERATURE, WATER (DEGREES CENTIGRADE)"

df = pd.read_csv(csv, low_memory=False, encoding_errors="replace")
df = df[(df["Parameter Name"] == param) & (df["End Depth"] <= 0.5)]  # surface samples
df["year"] = pd.to_datetime(df["End Date"], errors="coerce").dt.year

annual = (df.groupby(["Station ID", "Station Description", "Station Latitude",
                      "Station Longitude", "year"])
            .Value.agg(mean="mean", samples="size").reset_index()
            .sort_values("year"))

lo, hi = annual["mean"].quantile([0.03, 0.97])  # fixed colour scale across frames

fig = px.scatter_map(
    annual, lat="Station Latitude", lon="Station Longitude",
    color="mean", size="samples", size_max=14,
    hover_name="Station Description", hover_data={"mean": ":.3f", "samples": True},
    animation_frame="year", range_color=[lo, hi],
    color_continuous_scale="Magma_r", zoom=10.3,
    center={"lat": 29.42, "lon": -94.82},
    title=param.title(),
)
fig.write_html("bay_map_over_time.html")
print("Wrote bay_map_over_time.html")
