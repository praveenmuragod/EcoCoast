"""
EcoCoast - Sample Data Generator
=================================
Creates Sentinel-2-style multi-band satellite imagery for Ullal, Karnataka
across 3 epochs (2020, 2022, 2024) showing realistic shoreline erosion.

Bands generated (Sentinel-2 convention):
- Band 3 (Green, 560nm)
- Band 8 (NIR, 842nm)
- Band 11 (SWIR, 1610nm)

These are the bands needed for NDWI (Green-NIR)/(Green+NIR)
and MNDWI (Green-SWIR)/(Green+SWIR) calculations.

Each tile is 512x512 pixels at ~10m resolution = ~5km x 5km area,
roughly covering the Ullal/Someshwara beach stretch.
"""

import numpy as np
import os

# ---- Geographic anchor for Ullal, Karnataka ----
ULLAL_CENTER_LAT = 12.8095
ULLAL_CENTER_LON = 74.8420
PIXEL_SIZE_M = 10
TILE_SIZE = 512

np.random.seed(42)


def create_coastline(year_offset_m: float, tile_size: int = TILE_SIZE) -> np.ndarray:
    """
    Returns a binary mask (1 = water, 0 = land) representing coastline
    that has retreated inland by `year_offset_m` meters relative to 2020 baseline.

    Coastline runs roughly N-S with natural curves & a small bay,
    matching Ullal's actual geography.
    """
    H = W = tile_size
    mask = np.zeros((H, W), dtype=np.float32)

    # Base coastline x-position (water to the west, land to the east)
    # In 2020 baseline, coastline is around column 200
    base_x = 200

    # Erosion shifts coastline EASTWARD (land lost to sea) by `year_offset_m`
    pixel_shift = year_offset_m / PIXEL_SIZE_M

    for y in range(H):
        # Natural sinusoidal coast shape + bay around y=300
        wave = 25 * np.sin(y / 40.0) + 15 * np.sin(y / 15.0)
        bay = -40 * np.exp(-((y - 300) ** 2) / 2000)  # small bay indent
        coast_x = base_x + wave + bay + pixel_shift

        # Add micro-noise for realism
        coast_x += np.random.normal(0, 1.5)

        # Smooth transition (water=1, land=0) using a sigmoid edge
        x_range = np.arange(W)
        transition = 1 / (1 + np.exp((x_range - coast_x) / 1.5))
        mask[y, :] = transition

    return mask


def water_mask_to_bands(water_mask: np.ndarray) -> dict:
    """
    Converts an idealized water mask into realistic-looking
    Green / NIR / SWIR reflectance bands (values 0-1).

    Real-world physics:
    - Water:  HIGH green, LOW NIR, LOW SWIR
    - Land:   MED green, HIGH NIR, MED-HIGH SWIR (vegetation/sand mix)
    """
    H, W = water_mask.shape

    # ---- Land-cover variation (vegetation patches, sand, urban) ----
    land_texture = np.zeros((H, W), dtype=np.float32)
    # Random vegetation patches inland
    for _ in range(15):
        cy, cx = np.random.randint(0, H), np.random.randint(250, W)
        radius = np.random.randint(20, 60)
        yy, xx = np.ogrid[:H, :W]
        patch = ((yy - cy) ** 2 + (xx - cx) ** 2) <= radius ** 2
        land_texture[patch] += np.random.uniform(0.1, 0.3)
    land_texture = np.clip(land_texture, 0, 0.5)

    # Sandy beach strip near coast (within ~50m of waterline)
    beach_mask = np.zeros((H, W), dtype=np.float32)
    for y in range(H):
        for offset in range(2, 8):
            # find beach pixels (where water_mask transitions)
            row = water_mask[y]
            edge = np.where(np.abs(np.diff(row)) > 0.1)[0]
            if len(edge) > 0:
                e = edge[0]
                if e + offset < W:
                    beach_mask[y, e + offset] = 1.0

    # ---- Construct each band ----
    # GREEN (high in water due to scattering, medium on land)
    green = (
        0.18 * water_mask                    # water reflects green
        + 0.10 * (1 - water_mask)            # base land
        + 0.05 * beach_mask                  # bright sandy beach
        - 0.06 * land_texture                # vegetation absorbs green
    )

    # NIR (very low in water — water absorbs NIR strongly; high in vegetation)
    nir = (
        0.02 * water_mask                    # water near-zero NIR
        + 0.22 * (1 - water_mask)            # land base
        + 0.30 * land_texture                # vegetation HIGHLY reflective in NIR
        + 0.10 * beach_mask                  # sand reflects NIR moderately
    )

    # SWIR (low in water, high on dry land/sand)
    swir = (
        0.03 * water_mask
        + 0.25 * (1 - water_mask)
        + 0.15 * land_texture
        + 0.20 * beach_mask
    )

    # Add atmospheric noise / sensor noise
    green += np.random.normal(0, 0.012, (H, W))
    nir += np.random.normal(0, 0.015, (H, W))
    swir += np.random.normal(0, 0.014, (H, W))

    # Clip to valid reflectance range
    green = np.clip(green, 0, 1)
    nir = np.clip(nir, 0, 1)
    swir = np.clip(swir, 0, 1)

    return {"green": green, "nir": nir, "swir": swir, "water_truth": water_mask}


def generate_year(year: int, erosion_m: float, output_dir: str):
    """Generate and save a year of imagery."""
    print(f"Generating {year} (erosion offset: {erosion_m:.1f}m inland)...")
    water = create_coastline(year_offset_m=erosion_m)
    bands = water_mask_to_bands(water)

    # Save as compressed .npz with all bands
    out_path = os.path.join(output_dir, f"ullal_{year}.npz")
    np.savez_compressed(
        out_path,
        green=bands["green"].astype(np.float32),
        nir=bands["nir"].astype(np.float32),
        swir=bands["swir"].astype(np.float32),
        water_truth=bands["water_truth"].astype(np.float32),
        year=year,
        center_lat=ULLAL_CENTER_LAT,
        center_lon=ULLAL_CENTER_LON,
        pixel_size_m=PIXEL_SIZE_M,
    )
    print(f"  Saved {out_path} ({os.path.getsize(out_path)/1024:.0f} KB)")


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(out_dir, exist_ok=True)

    # Ullal real-world erosion: ~8-10 m/year
    # 2020 = baseline (0m offset)
    # 2022 = ~18m retreat
    # 2024 = ~38m retreat (accelerating, matches real Ullal data)
    generate_year(2020, 0.0, out_dir)
    generate_year(2022, 18.0, out_dir)
    generate_year(2024, 38.0, out_dir)

    print("\nAll sample data generated successfully.")
    print(f"Location: Ullal, Karnataka ({ULLAL_CENTER_LAT}°N, {ULLAL_CENTER_LON}°E)")
    print("Resolution: 10m/pixel (Sentinel-2 native)")
    print("Coverage: ~5km x 5km tile per epoch")
