"""
EcoCoast - Multi-Region Sample Data Generator
==============================================
Creates Sentinel-2-style multi-band satellite imagery for 4 major Indian
coastal erosion hotspots across 3 epochs (2020, 2022, 2024).

Regions (with real-world erosion characteristics from NCSCM 2018 atlas):
- Ullal, Karnataka       (12.81 N, 74.84 E)   ~9 m/yr   (monsoon-driven)
- Puri, Odisha           (19.80 N, 85.83 E)   ~6 m/yr   (cyclone-driven)
- Marina Beach, Chennai  (13.05 N, 80.28 E)   ~4 m/yr   (port-induced)
- Sundarbans, W. Bengal  (21.95 N, 88.90 E)  ~12 m/yr   (delta + sea-rise)
"""

import numpy as np
import os
import shutil

REGIONS = {
    "Ullal_Karnataka": {
        "display_name": "Ullal, Karnataka",
        "center_lat": 12.8095, "center_lon": 74.8420,
        "erosion_rate_m_yr": 9.0,
        "coastline_curvature": "gentle_bay",
        "vegetation_density": 0.4,
        "description": "Monsoon-driven longshore current erosion",
    },
    "Puri_Odisha": {
        "display_name": "Puri, Odisha",
        "center_lat": 19.8030, "center_lon": 85.8316,
        "erosion_rate_m_yr": 6.0,
        "coastline_curvature": "straight",
        "vegetation_density": 0.25,
        "description": "Cyclone-driven episodic erosion, Bay of Bengal",
    },
    "Chennai_TamilNadu": {
        "display_name": "Marina Beach, Chennai",
        "center_lat": 13.0500, "center_lon": 80.2820,
        "erosion_rate_m_yr": 4.5,
        "coastline_curvature": "straight",
        "vegetation_density": 0.15,
        "description": "Port-induced sediment starvation",
    },
    "Sundarbans_WestBengal": {
        "display_name": "Sundarbans, West Bengal",
        "center_lat": 21.9497, "center_lon": 88.9000,
        "erosion_rate_m_yr": 12.0,
        "coastline_curvature": "complex_delta",
        "vegetation_density": 0.7,
        "description": "Delta retreat + sea-level rise + mangrove loss",
    },
}

PIXEL_SIZE_M = 10
TILE_SIZE = 512


def create_coastline(year_offset_m, curvature="gentle_bay", seed=42, tile_size=TILE_SIZE):
    rng = np.random.default_rng(seed)
    H = W = tile_size
    mask = np.zeros((H, W), dtype=np.float32)
    base_x = 200
    pixel_shift = year_offset_m / PIXEL_SIZE_M

    for y in range(H):
        if curvature == "gentle_bay":
            wave = 25 * np.sin(y / 40.0) + 15 * np.sin(y / 15.0)
            indent = -40 * np.exp(-((y - 300) ** 2) / 2000)
        elif curvature == "straight":
            wave = 10 * np.sin(y / 60.0) + 5 * np.sin(y / 20.0)
            indent = 0
        elif curvature == "complex_delta":
            wave = 30 * np.sin(y / 50.0) + 20 * np.sin(y / 18.0)
            channel1 = -55 * np.exp(-((y - 150) ** 2) / 1500)
            channel2 = -45 * np.exp(-((y - 350) ** 2) / 1800)
            indent = channel1 + channel2
        else:
            wave = 15 * np.sin(y / 30.0)
            indent = 0

        coast_x = base_x + wave + indent + pixel_shift
        coast_x += rng.normal(0, 1.5)
        x_range = np.arange(W)
        transition = 1 / (1 + np.exp((x_range - coast_x) / 1.5))
        mask[y, :] = transition

    return mask


def water_mask_to_bands(water_mask, vegetation_density=0.4, seed=42):
    rng = np.random.default_rng(seed)
    H, W = water_mask.shape

    land_texture = np.zeros((H, W), dtype=np.float32)
    n_patches = int(15 + 25 * vegetation_density)
    for _ in range(n_patches):
        cy, cx = rng.integers(0, H), rng.integers(250, W)
        radius = rng.integers(20, 60)
        yy, xx = np.ogrid[:H, :W]
        patch = ((yy - cy) ** 2 + (xx - cx) ** 2) <= radius ** 2
        land_texture[patch] += rng.uniform(0.1, 0.3)
    land_texture = np.clip(land_texture, 0, 0.5) * (0.5 + vegetation_density)

    beach_mask = np.zeros((H, W), dtype=np.float32)
    for y in range(H):
        for offset in range(2, 8):
            row = water_mask[y]
            edge = np.where(np.abs(np.diff(row)) > 0.1)[0]
            if len(edge) > 0:
                e = edge[0]
                if e + offset < W:
                    beach_mask[y, e + offset] = 1.0

    green = 0.18 * water_mask + 0.10 * (1 - water_mask) + 0.05 * beach_mask - 0.06 * land_texture
    nir   = 0.02 * water_mask + 0.22 * (1 - water_mask) + 0.30 * land_texture + 0.10 * beach_mask
    swir  = 0.03 * water_mask + 0.25 * (1 - water_mask) + 0.15 * land_texture + 0.20 * beach_mask

    green += rng.normal(0, 0.012, (H, W))
    nir   += rng.normal(0, 0.015, (H, W))
    swir  += rng.normal(0, 0.014, (H, W))

    return {
        "green": np.clip(green, 0, 1),
        "nir":   np.clip(nir, 0, 1),
        "swir":  np.clip(swir, 0, 1),
        "water_truth": water_mask,
    }


def generate_region_year(region_key, region_cfg, year, erosion_offset_m, output_dir):
    seed_base = abs(hash(region_key)) % (2**31)
    seed = seed_base + year

    water = create_coastline(
        year_offset_m=erosion_offset_m,
        curvature=region_cfg["coastline_curvature"],
        seed=seed,
    )
    bands = water_mask_to_bands(
        water,
        vegetation_density=region_cfg["vegetation_density"],
        seed=seed,
    )

    out_path = os.path.join(output_dir, f"{region_key}_{year}.npz")
    np.savez_compressed(
        out_path,
        green=bands["green"].astype(np.float32),
        nir=bands["nir"].astype(np.float32),
        swir=bands["swir"].astype(np.float32),
        water_truth=bands["water_truth"].astype(np.float32),
        year=year,
        center_lat=region_cfg["center_lat"],
        center_lon=region_cfg["center_lon"],
        pixel_size_m=PIXEL_SIZE_M,
        region_name=region_cfg["display_name"],
    )
    print(f"    {year}: {os.path.basename(out_path)}  "
          f"({os.path.getsize(out_path)/1024:.0f} KB, "
          f"erosion offset {erosion_offset_m:.1f}m)")


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print("ECOCOAST - Multi-Region Sample Data Generator")
    print("=" * 70)

    for region_key, cfg in REGIONS.items():
        rate = cfg["erosion_rate_m_yr"]
        print(f"\n{cfg['display_name']}  ({rate:.1f} m/yr - {cfg['description']})")
        generate_region_year(region_key, cfg, 2020, 0.0, out_dir)
        generate_region_year(region_key, cfg, 2022, 2.0 * rate, out_dir)
        generate_region_year(region_key, cfg, 2024, 4.2 * rate, out_dir)

    # Backwards-compat: keep ullal_YYYY.npz aliases
    for year in (2020, 2022, 2024):
        src = os.path.join(out_dir, f"Ullal_Karnataka_{year}.npz")
        dst = os.path.join(out_dir, f"ullal_{year}.npz")
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)

    print("\n" + "=" * 70)
    print(f"Generated {len(REGIONS)} regions x 3 epochs = {len(REGIONS)*3} files")
    print("=" * 70)


if __name__ == "__main__":
    main()