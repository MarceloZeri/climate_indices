from pathlib import Path
from math import ceil
import os
import sys

project_proj_data = Path(sys.prefix) / "share" / "proj"
if (project_proj_data / "proj.db").exists():
    os.environ["PROJ_DATA"] = str(project_proj_data)

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import regionmask
import xarray as xr
from scipy.stats import skew


DATA_DIR = Path(
    "/Users/marcelozeri/Library/CloudStorage/GoogleDrive-marcelozeri@gmail.com/Meu Drive/Dados"
)
MAP_DIR = Path(
    "/Users/marcelozeri/Library/CloudStorage/OneDrive-Pessoal/Dados/IIS/Mapas"
)
OUTPUT_DIR = Path(__file__).resolve().parent

SPI_FILE = DATA_DIR / "SPI12_Xavier_BR.nc"
CDD_FILE = DATA_DIR / "cdd_annual_Xavier.nc"
CWD_FILE = DATA_DIR / "cwd_annual_Xavier.nc"
R50_FILE = DATA_DIR / "r50_annual_Xavier.nc"
PRECIPITATION_FILES = [
    Path("/Volumes/KINGSTON/Dados/Xavier/pr_19610101_19801231_BR-DWGD_UFES_UTEXAS_v_3.2.3.nc"),
    Path("/Volumes/KINGSTON/Dados/Xavier/pr_19810101_20001231_BR-DWGD_UFES_UTEXAS_v_3.2.3.nc"),
    Path("/Volumes/KINGSTON/Dados/Xavier/pr_20010101_20240320_BR-DWGD_UFES_UTEXAS_v_3.2.3.nc"),
]
STATES_FILE = MAP_DIR / "estadosl_2007.shp"

START_YEAR = 1961
END_YEAR = 2024
SPI_END_YEAR = 2023
SPI_DROUGHT_THRESHOLD = -1.0
MAP_EXTENT = [-75, -34, -34, 6]

METRICS = {
    "annual_precipitation": {
        "label": "Mean annual precipitation total (mm/year)",
        "sample_label": "Complete calendar years, 1961-2023; n=63",
        "cmap": "YlGnBu",
        "symmetric": False,
    },
    "cdd": {
        "label": "CDD - Mean consecutive dry days",
        "sample_label": "1961-2024; n=64",
        "cmap": "YlOrBr",
        "symmetric": False,
    },
    "cwd": {
        "label": "CWD - Mean consecutive wet days",
        "sample_label": "1961-2024; n=64",
        "cmap": "YlGnBu",
        "symmetric": False,
    },
    "r50": {
        "label": "R50 - Days with precipitation > 50 mm",
        "sample_label": "Annual mean, 1961-2024; n=64",
        "cmap": "Blues",
        "symmetric": False,
    },
}


def load_annual_metric(path, variable, name):
    dataset = xr.open_dataset(path, chunks={"time": 16, "lat": 100, "lon": 100})
    return dataset, dataset[variable].rename(name)


def period_mean(data, december_only=False):
    effective_end = SPI_END_YEAR if december_only else END_YEAR
    selected = data.sel(time=slice(str(START_YEAR), str(effective_end)))
    if december_only:
        selected = selected.where(selected.time.dt.month == 12, drop=True)
    if selected.sizes.get("time", 0) == 0:
        raise ValueError(f"No data available for {START_YEAR}-{effective_end}.")
    return selected.mean(dim="time", skipna=True).compute(), selected.sizes["time"]


def plot_metrics(metric_data, states_feature, world_feature):
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(18, 14),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )

    for ax, metric_key in zip(axes.flat, METRICS):
        settings = METRICS[metric_key]
        data, sample_count = metric_data[metric_key]
        value_min = float(data.min(skipna=True))
        value_max = float(data.max(skipna=True))
        if settings["symmetric"]:
            color_limit = max(abs(value_min), abs(value_max)) or 1
            vmin, vmax = -color_limit, color_limit
        else:
            vmin, vmax = value_min, value_max
            if vmin == vmax:
                padding = max(abs(vmin) * 0.01, 1e-6)
                vmin -= padding
                vmax += padding

        mappable = data.plot(
            ax=ax,
            transform=ccrs.PlateCarree(),
            add_colorbar=False,
            cmap=settings["cmap"],
            vmin=vmin,
            vmax=vmax,
        )
        ax.add_feature(states_feature)
        ax.add_feature(world_feature)
        ax.coastlines(resolution="10m", linewidth=0.7)
        ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
        ax.set_title(
            f"{settings['label']}\n{settings['sample_label']}",
            fontsize=11,
            fontweight="bold",
            pad=9,
        )
        fig.colorbar(mappable, ax=ax, orientation="vertical", shrink=0.76, pad=0.025)

    fig.subplots_adjust(left=0.035, right=0.97, bottom=0.035, top=0.97, wspace=0.08, hspace=0.16)
    output_path = OUTPUT_DIR / "mapa_metricas_media_1961_2024_2x2.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {output_path}")


def plot_spi_drought_metrics(drought_frequency, drought_severity, states_feature, world_feature):
    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(16, 7),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    panels = [
        (
            axes[0],
            drought_frequency,
            "December drought frequency (SPI12 <= -1)",
            "YlOrRd",
            0,
            max(5, ceil(float(drought_frequency.max(skipna=True)) / 5) * 5),
        ),
        (
            axes[1],
            drought_severity,
            "Mean SPI12 during drought Decembers",
            "RdYlBu",
            None,
            -1,
        ),
    ]

    for ax, data, title, cmap, vmin, vmax in panels:
        if vmin is None:
            vmin = float(data.quantile(0.02, skipna=True))
        mappable = data.plot(
            ax=ax,
            transform=ccrs.PlateCarree(),
            add_colorbar=False,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.add_feature(states_feature)
        ax.add_feature(world_feature)
        ax.coastlines(resolution="10m", linewidth=0.7)
        ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        colorbar = fig.colorbar(mappable, ax=ax, orientation="vertical", shrink=0.78, pad=0.025)
        colorbar.set_label("Percent of Decembers" if "frequency" in title else "SPI12")

    fig.suptitle("SPI12 drought conditions, December 1961-2023", fontsize=16, fontweight="bold")
    fig.subplots_adjust(left=0.04, right=0.97, bottom=0.10, top=0.87, wspace=0.08)
    fig.text(
        0.5,
        0.035,
        "Drought is defined as SPI12 <= -1. Severity is averaged only across drought Decembers.",
        ha="center",
        fontsize=9,
    )
    output_path = OUTPUT_DIR / "mapa_spi12_condicoes_seca_1961_2023.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {output_path}")


def calculate_spi_skewness(spi_december, mask):
    december = spi_december.where(mask).compute()
    values_by_cell = december.values.reshape(december.sizes["time"], -1)
    valid_cells = np.isfinite(values_by_cell).sum(axis=0) >= 30
    cell_skewness = skew(
        values_by_cell[:, valid_cells],
        axis=0,
        nan_policy="omit",
        bias=False,
    )

    latitude_weights = np.cos(np.deg2rad(december.lat))
    regional_series = december.weighted(latitude_weights).mean(
        ("lat", "lon"), skipna=True
    ).values
    regional_skewness = float(skew(regional_series, bias=False, nan_policy="omit"))
    median_cell_skewness = float(np.median(cell_skewness))
    negative_fraction = float(np.mean(cell_skewness < -0.1) * 100)
    near_zero_fraction = float(np.mean(np.abs(cell_skewness) <= 0.1) * 100)
    positive_fraction = float(np.mean(cell_skewness > 0.1) * 100)
    skew_grid = np.full(december.sizes["lat"] * december.sizes["lon"], np.nan)
    skew_grid[valid_cells] = cell_skewness
    skew_map = xr.DataArray(
        skew_grid.reshape(december.sizes["lat"], december.sizes["lon"]),
        dims=("lat", "lon"),
        coords={"lat": december.lat, "lon": december.lon},
        name="spi12_december_skewness",
        attrs={
            "long_name": "Bias-corrected Fisher-Pearson skewness of December SPI12",
            "units": "1",
            "sample_period": f"{START_YEAR}-{SPI_END_YEAR}",
        },
    )

    print(f"December SPI12 skewness, {START_YEAR}-{SPI_END_YEAR} (n={december.sizes['time']}):")
    print(f"  Area-mean time series skewness: {regional_skewness:+.4f}")
    print(f"  Median grid-cell skewness: {median_cell_skewness:+.4f}")
    print(
        "  Grid cells: "
        f"{negative_fraction:.1f}% negative (< -0.1), "
        f"{near_zero_fraction:.1f}% near zero (-0.1 to +0.1), "
        f"{positive_fraction:.1f}% positive (> +0.1)"
    )
    return {
        "regional": regional_skewness,
        "median_cell": median_cell_skewness,
        "map": skew_map,
    }


def plot_spi_skewness(skew_map, states_feature, world_feature):
    finite_values = skew_map.values[np.isfinite(skew_map.values)]
    limit = float(np.quantile(np.abs(finite_values), 0.98))
    if limit == 0:
        limit = 1

    fig, ax = plt.subplots(
        figsize=(11, 9),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    mappable = skew_map.plot(
        ax=ax,
        transform=ccrs.PlateCarree(),
        add_colorbar=False,
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
    )
    ax.add_feature(states_feature)
    ax.add_feature(world_feature)
    ax.coastlines(resolution="10m", linewidth=0.7)
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.set_title(
        f"December SPI12 skewness by grid cell ({START_YEAR}-{SPI_END_YEAR}; n=63)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    colorbar = fig.colorbar(mappable, ax=ax, orientation="vertical", shrink=0.78, pad=0.035)
    colorbar.set_label("Bias-corrected Fisher-Pearson skewness (dimensionless)")
    fig.text(
        0.5,
        0.025,
        "Red: longer negative tail (more/extreme dry anomalies); blue: longer positive tail. "
        "Color scale is symmetric and clipped at the 98th percentile of absolute skewness.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=[0.02, 0.05, 0.96, 0.95])
    output_path = OUTPUT_DIR / "mapa_spi12_skewness_dezembro_por_pixel_1961_2023.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {output_path}")


def main():
    required_files = [SPI_FILE, CDD_FILE, CWD_FILE, R50_FILE, STATES_FILE, *PRECIPITATION_FILES]
    missing = [path for path in required_files if not path.exists()]
    if missing:
        missing_list = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Required files not found:\n{missing_list}")

    datasets = []
    try:
        spi_dataset = xr.open_dataset(
            SPI_FILE,
            chunks={"time": 120, "lat": 100, "lon": 100},
        )
        datasets.append(spi_dataset)
        spi = spi_dataset["spi12"]

        cdd_dataset, cdd = load_annual_metric(CDD_FILE, "pr", "cdd")
        cwd_dataset, cwd = load_annual_metric(CWD_FILE, "pr", "cwd")
        r50_dataset, r50 = load_annual_metric(R50_FILE, "r50", "r50")
        datasets.extend([cdd_dataset, cwd_dataset, r50_dataset])

        precipitation_dataset = xr.open_mfdataset(
            [str(path) for path in PRECIPITATION_FILES],
            combine="by_coords",
            chunks={"time": 365, "latitude": 100, "longitude": 100},
            parallel=True,
        ).rename({"latitude": "lat", "longitude": "lon"})
        datasets.append(precipitation_dataset)
        precipitation = precipitation_dataset["pr"]
        annual_precipitation = precipitation.resample(time="YS").sum(min_count=1)
        valid_days = precipitation.notnull().resample(time="YS").sum()
        expected_days = annual_precipitation.time.dt.days_in_year
        annual_precipitation = annual_precipitation.where(valid_days == expected_days)
        annual_precipitation = annual_precipitation.sel(
            time=slice(str(START_YEAR), str(SPI_END_YEAR))
        )
        annual_precipitation.attrs["units"] = "mm/year"
        annual_precipitation = annual_precipitation.rename("annual_precipitation")

        states = gpd.read_file(STATES_FILE)
        if states.crs is not None and states.crs.to_epsg() != 4326:
            states = states.to_crs("EPSG:4326")
        mask = regionmask.mask_geopandas(states, cdd.lon, cdd.lat).notnull()

        metric_sources = {
            "annual_precipitation": (annual_precipitation.where(mask), False),
            "cdd": (cdd.where(mask), False),
            "cwd": (cwd.where(mask), False),
            "r50": (r50.where(mask), False),
        }

        metric_data = {}
        for metric_key, (data, december_only) in metric_sources.items():
            if metric_key == "annual_precipitation":
                annual_values = data.sel(
                    time=slice(str(START_YEAR), str(SPI_END_YEAR))
                )
                result = annual_values.mean("time", skipna=True).compute()
                sample_count = annual_values.sizes["time"]
            else:
                result, sample_count = period_mean(data, december_only=december_only)
            metric_data[metric_key] = (result.where(mask).compute(), sample_count)

        spi_december = spi.where(spi.time.dt.month == 12, drop=True).sel(
            time=slice(str(START_YEAR), str(SPI_END_YEAR))
        )
        extreme_index = abs(spi_december).fillna(-np.inf).argmax("time").compute()
        spi_extreme = spi_december.isel(time=extreme_index).compute()
        metric_data["spi12"] = (spi_extreme.where(mask), spi_december.sizes["time"])

        spi_skew_summary = calculate_spi_skewness(spi_december, mask)
        drought_mask = spi_december <= SPI_DROUGHT_THRESHOLD
        valid_counts = spi_december.notnull().sum("time")
        drought_frequency = (
            drought_mask.sum("time") / valid_counts.where(valid_counts > 0) * 100
        ).where(mask).compute()
        drought_severity = spi_december.where(drought_mask).mean("time", skipna=True).where(mask).compute()

        states_feature = cfeature.ShapelyFeature(
            states.geometry,
            ccrs.PlateCarree(),
            facecolor="none",
            edgecolor="black",
            linewidth=0.45,
        )
        world_path = MAP_DIR / "Longitude_Graticules_and_World_Countries_Boundaries-shp" / "bordas.shp"
        world = gpd.read_file(world_path)
        if world.crs is not None and world.crs.to_epsg() != 4326:
            world = world.to_crs("EPSG:4326")
        world_feature = cfeature.ShapelyFeature(
            world.geometry,
            ccrs.PlateCarree(),
            facecolor="none",
            edgecolor="#444444",
            linewidth=0.35,
        )

        plot_metrics(metric_data, states_feature, world_feature)
        plot_spi_drought_metrics(drought_frequency, drought_severity, states_feature, world_feature)
        plot_spi_skewness(spi_skew_summary["map"], states_feature, world_feature)
    finally:
        for dataset in datasets:
            dataset.close()


if __name__ == "__main__":
    main()