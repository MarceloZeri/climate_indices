from io import BytesIO
from pathlib import Path
import os
import sys
from urllib.request import urlopen

project_proj_data = Path(sys.prefix) / "share" / "proj"
if (project_proj_data / "proj.db").exists():
    os.environ["PROJ_DATA"] = str(project_proj_data)

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, Normalize
from matplotlib.patches import Patch
import numpy as np
from rasterio.features import geometry_mask
from rasterio.transform import from_bounds


MAP_DIR = Path(
    "/Users/marcelozeri/Library/CloudStorage/GoogleDrive-marcelozeri@gmail.com/Meu Drive/Biblioteca/mapas"
)
BIOMES_FILE = MAP_DIR / "Biomas_250mil" / "lm_bioma_250.shp"
STATES_FILE = MAP_DIR / "estadosl_2007.shp"
WORLD_FILE = MAP_DIR / "Longitude_Graticules_and_World_Countries_Boundaries-shp" / "bordas.shp"
OUTPUT_FILE = Path(__file__).resolve().parent / "mapa_biomas_topografia.png"
TILE_CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "terrarium"

MAP_EXTENT = (-75, -34, -34, 6)
TILE_ZOOM = 6
TILE_SIZE = 256
WEB_MERCATOR_LIMIT = 20037508.342789244
TILE_URL = "https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{z}/{x}/{y}.png"
BIOME_COLORS = {
    "Amazônia": "#1f77b4",
    "Caatinga": "#ff7f0e",
    "Cerrado": "#2ca02c",
    "Mata Atlântica": "#d62728",
    "Pampa": "#9467bd",
    "Pantanal": "#8c564b",
}
BIOME_LABELS = {
    "Amazônia": "Amazon",
    "Caatinga": "Caatinga",
    "Cerrado": "Cerrado",
    "Mata Atlântica": "Atlantic Forest",
    "Pampa": "Pampa",
    "Pantanal": "Pantanal",
}


def load_wgs84(path):
    frame = gpd.read_file(path)
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    elif frame.crs.to_epsg() != 4326:
        frame = frame.to_crs("EPSG:4326")
    return frame


def lon_lat_to_tile(lon, lat, zoom):
    tile_count = 2**zoom
    x = int((lon + 180) / 360 * tile_count)
    lat_radians = np.radians(lat)
    y = int((1 - np.arcsinh(np.tan(lat_radians)) / np.pi) / 2 * tile_count)
    return (
        min(max(x, 0), tile_count - 1),
        min(max(y, 0), tile_count - 1),
    )


def read_terrarium_tile(x, y):
    tile_path = TILE_CACHE_DIR / str(TILE_ZOOM) / str(x) / f"{y}.png"
    if not tile_path.exists():
        tile_path.parent.mkdir(parents=True, exist_ok=True)
        url = TILE_URL.format(z=TILE_ZOOM, x=x, y=y)
        with urlopen(url, timeout=30) as response:
            tile_path.write_bytes(response.read())

    tile = mpimg.imread(BytesIO(tile_path.read_bytes()), format="png")
    rgb = np.rint(tile[:, :, :3] * 255).astype(np.uint16)
    return rgb[:, :, 0] * 256 + rgb[:, :, 1] + rgb[:, :, 2] / 256 - 32768


def read_topography_crop():
    west, east, south, north = MAP_EXTENT
    x_min, y_max = lon_lat_to_tile(west, south, TILE_ZOOM)
    x_max, y_min = lon_lat_to_tile(east, north, TILE_ZOOM)

    elevation = np.empty(
        ((y_max - y_min + 1) * TILE_SIZE, (x_max - x_min + 1) * TILE_SIZE),
        dtype=np.float32,
    )
    for y in range(y_min, y_max + 1):
        for x in range(x_min, x_max + 1):
            tile = read_terrarium_tile(x, y)
            row = (y - y_min) * TILE_SIZE
            column = (x - x_min) * TILE_SIZE
            elevation[row : row + TILE_SIZE, column : column + TILE_SIZE] = tile

    tile_count = 2**TILE_ZOOM
    tile_span = 2 * WEB_MERCATOR_LIMIT / tile_count
    raster_extent = (
        x_min * tile_span - WEB_MERCATOR_LIMIT,
        (x_max + 1) * tile_span - WEB_MERCATOR_LIMIT,
        WEB_MERCATOR_LIMIT - (y_max + 1) * tile_span,
        WEB_MERCATOR_LIMIT - y_min * tile_span,
    )
    return elevation, raster_extent, tile_span / TILE_SIZE


def main():
    required_files = [BIOMES_FILE, STATES_FILE, WORLD_FILE]
    missing = [path for path in required_files if not path.exists()]
    if missing:
        missing_list = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Required map data not found:\n{missing_list}")

    biomes = load_wgs84(BIOMES_FILE)
    states = load_wgs84(STATES_FILE)
    world = load_wgs84(WORLD_FILE)

    figure, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(17, 9),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    biome_ax, topography_ax = axes

    for ax in axes:
        ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.OCEAN, facecolor="#d9edf2", zorder=0)
        ax.add_feature(
            cfeature.ShapelyFeature(
                world.geometry,
                ccrs.PlateCarree(),
                facecolor="#f4f3ef",
                edgecolor="#777777",
                linewidth=0.45,
            ),
            zorder=0.5,
        )
        ax.add_feature(
            cfeature.ShapelyFeature(
                states.geometry,
                ccrs.PlateCarree(),
                facecolor="none",
                edgecolor="#343434",
                linewidth=0.35,
            ),
            zorder=3,
        )
        ax.coastlines(resolution="10m", linewidth=0.65, zorder=4)

    for biome_name, color in BIOME_COLORS.items():
        geometry = biomes.loc[biomes["Bioma"] == biome_name, "geometry"]
        biome_ax.add_geometries(
            geometry,
            ccrs.PlateCarree(),
            facecolor=color,
            edgecolor="white",
            linewidth=0.4,
            alpha=0.78,
            zorder=2,
        )

    legend_handles = [
        Patch(
            facecolor=BIOME_COLORS[name],
            edgecolor="white",
            label=BIOME_LABELS[name],
        )
        for name in BIOME_COLORS
    ]
    biome_ax.legend(
        handles=legend_handles,
        title="Brazilian biomes",
        loc="lower left",
        frameon=True,
        framealpha=0.92,
        fontsize=9,
        title_fontsize=10,
    )
    biome_ax.set_title("Biomes of Brazil", fontsize=14, fontweight="bold", pad=10)

    topography, raster_extent, pixel_size = read_topography_crop()
    brazil_geometry = states.geometry.union_all()
    brazil_geometry = gpd.GeoSeries([brazil_geometry], crs=states.crs).to_crs("EPSG:3857").iloc[0]
    raster_transform = from_bounds(
        raster_extent[0],
        raster_extent[2],
        raster_extent[1],
        raster_extent[3],
        width=topography.shape[1],
        height=topography.shape[0],
    )
    brazil_mask = geometry_mask(
        [brazil_geometry],
        out_shape=topography.shape,
        transform=raster_transform,
        invert=True,
    )
    topography_cmap = plt.get_cmap("terrain")
    topography_norm = Normalize(vmin=0, vmax=3000)
    shaded_topography = LightSource(azdeg=315, altdeg=45).shade(
        topography,
        cmap=topography_cmap,
        norm=topography_norm,
        dx=pixel_size,
        dy=pixel_size,
    )
    shaded_topography[~brazil_mask, 3] = 0
    topography_ax.imshow(
        shaded_topography,
        extent=raster_extent,
        origin="upper",
        transform=ccrs.epsg(3857),
        zorder=1,
    )
    colorbar_ax = figure.add_axes([0.64, 0.045, 0.3, 0.02])
    figure.colorbar(
        ScalarMappable(norm=topography_norm, cmap=topography_cmap),
        cax=colorbar_ax,
        orientation="horizontal",
        label="Elevation (m)",
    )
    topography_ax.set_title("Brazil elevation (shaded relief)", fontsize=14, fontweight="bold", pad=10)
    topography_ax.text(
        0.02,
        0.025,
        "Mapzen Terrain Tiles (ETOPO1)",
        transform=topography_ax.transAxes,
        fontsize=9,
        color="#222222",
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 3},
        zorder=5,
    )

    figure.subplots_adjust(left=0.025, right=0.985, bottom=0.1, top=0.93, wspace=0.06)
    figure.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Figure saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()