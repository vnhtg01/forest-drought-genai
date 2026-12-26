# Data

The NetCDF file is not in the repository. Sampling from the shipped checkpoints does not need it; training
and evaluation do.

Source: [Fire danger indices historical data, Copernicus Emergency Management Service](https://ewds.climate.copernicus.eu/datasets/cems-fire-historical-v1)
(DOI [10.24381/cds.0e89c522](https://doi.org/10.24381/cds.0e89c522)). Create a free EWDS account, accept
the licence of the dataset, and select on the download form:

| Field | Value |
|---|---|
| Product type | Reanalysis |
| Variable | Drought code |
| Dataset type | Consolidated dataset |
| Years | 2016 to 2025, every day |
| Grid | 0.25 / 0.25 |
| Area | North 51.5, West -5.5, South 41, East 10 |

The loader expects one file, `data/effis_dc_france_2016_01-2025_12.nc`, with the variable `drtcode` on the
dimensions `valid_time` (3653), `latitude` (43) and `longitude` (63). To use another name, change `data:` in
`configs/default.yaml`.
