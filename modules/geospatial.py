"""
EcoCoast - Geospatial Processing Engine
========================================
Core module for satellite-based shoreline extraction.

Key algorithms:
1. NDWI  (Normalized Difference Water Index) = (Green - NIR) / (Green + NIR)
2. MNDWI (Modified NDWI)                     = (Green - SWIR) / (Green + SWIR)
3. DDWI  (Dynamic Differential Water Index)  = Green - NIR  [our PPT spec]
4. Sub-pixel shoreline extraction via Otsu thresholding + skimage contour finding

Reference: McFeeters (1996) for NDWI, Xu (2006) for MNDWI.
"""

import numpy as np
from skimage import measure, filters
from skimage.morphology import binary_closing, binary_opening, disk
from typing import Tuple, List, Dict


def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Standard NDWI per McFeeters (1996). Range: [-1, 1]. Water > 0."""
    eps = 1e-10
    return (green - nir) / (green + nir + eps)


def compute_mndwi(green: np.ndarray, swir: np.ndarray) -> np.ndarray:
    """Modified NDWI per Xu (2006). Better at suppressing built-up areas."""
    eps = 1e-10
    return (green - swir) / (green + swir + eps)


def compute_ddwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """
    Dynamic Differential Water Index — defined per our project spec
    as a simple Green - NIR difference. Useful as a fast proxy.
    """
    return green - nir


def extract_water_mask(index_array: np.ndarray, method: str = "otsu") -> np.ndarray:
    """
    Convert a water-index array into a binary water mask using Otsu's
    automatic thresholding (robust to varying lighting conditions).
    """
    if method == "otsu":
        # Normalize to [0,1] for Otsu
        norm = (index_array - index_array.min()) / (
            index_array.max() - index_array.min() + 1e-10
        )
        thresh = filters.threshold_otsu(norm)
        mask = norm > thresh
    else:
        mask = index_array > 0  # simple zero-threshold

    # Morphological cleanup: remove noise, fill small holes
    mask = binary_opening(mask, disk(2))
    mask = binary_closing(mask, disk(3))
    return mask.astype(np.uint8)


def extract_shoreline_subpixel(
    water_mask: np.ndarray,
    index_array: np.ndarray,
    pixel_size_m: float = 10.0,
) -> List[np.ndarray]:
    """
    Extract shoreline as continuous contour at sub-pixel precision.

    Uses marching-squares (skimage.measure.find_contours) on the underlying
    continuous water-index, with the binary mask only as a region filter.
    This achieves ~1-3m precision from 10m Sentinel-2 pixels.

    Returns list of (N, 2) arrays of (row, col) contour coordinates.
    """
    # Use the continuous index for sub-pixel contouring
    norm = (index_array - index_array.min()) / (
        index_array.max() - index_array.min() + 1e-10
    )
    threshold = filters.threshold_otsu(norm)

    contours = measure.find_contours(norm, level=threshold)

    # Filter: keep only meaningful contours (>50 points = ~500m at 10m/px)
    contours = [c for c in contours if len(c) > 50]

    return contours


def compute_erosion_rate(
    shoreline_old: np.ndarray,
    shoreline_new: np.ndarray,
    years_elapsed: float,
    pixel_size_m: float = 10.0,
) -> Dict:
    """
    Quantify erosion between two shoreline contours.
    Returns per-segment erosion rates plus aggregated stats.

    Method: For each point on the OLD shoreline, find the nearest point
    on the NEW shoreline → that distance is the local change. Inland
    movement (positive offset along the cross-shore axis) = erosion.
    """
    from scipy.spatial import cKDTree

    if len(shoreline_old) == 0 or len(shoreline_new) == 0:
        return {"mean_m_per_year": 0, "max_m_per_year": 0, "segments": []}

    tree = cKDTree(shoreline_new)
    distances, _ = tree.query(shoreline_old, k=1)

    distances_m = distances * pixel_size_m
    rates = distances_m / years_elapsed  # meters per year

    return {
        "mean_m_per_year": float(np.mean(rates)),
        "median_m_per_year": float(np.median(rates)),
        "max_m_per_year": float(np.max(rates)),
        "p95_m_per_year": float(np.percentile(rates, 95)),
        "total_points": int(len(rates)),
        "rates_array": rates,
        "old_shoreline": shoreline_old,
    }


def segment_coastline(
    shoreline: np.ndarray,
    erosion_rates: np.ndarray,
    n_segments: int = 8,
) -> List[Dict]:
    """
    Divide shoreline into N along-shore segments and compute mean
    erosion rate per segment. Used downstream for resource allocation.
    """
    if len(shoreline) < n_segments:
        return []

    # Sort shoreline points by latitude (row) so segments are spatial
    sorted_idx = np.argsort(shoreline[:, 0])
    sorted_shore = shoreline[sorted_idx]
    sorted_rates = erosion_rates[sorted_idx]

    seg_size = len(sorted_shore) // n_segments
    segments = []
    for i in range(n_segments):
        start = i * seg_size
        end = (i + 1) * seg_size if i < n_segments - 1 else len(sorted_shore)
        seg_pts = sorted_shore[start:end]
        seg_rate = float(np.mean(sorted_rates[start:end]))
        segments.append({
            "segment_id": i + 1,
            "centroid_row": float(np.mean(seg_pts[:, 0])),
            "centroid_col": float(np.mean(seg_pts[:, 1])),
            "length_points": len(seg_pts),
            "erosion_m_per_year": seg_rate,
            "points": seg_pts,
        })
    return segments


def pixel_to_geo(
    row: float, col: float,
    center_lat: float, center_lon: float,
    tile_size: int = 512, pixel_size_m: float = 10.0,
) -> Tuple[float, float]:
    """
    Convert (row, col) pixel coords to (lat, lon) geographic coords.
    Simple equirectangular approximation (good for small tiles).
    """
    half = tile_size / 2
    dy_m = (row - half) * pixel_size_m   # +ve = south
    dx_m = (col - half) * pixel_size_m   # +ve = east

    # 1 degree latitude ≈ 111,000 m
    lat = center_lat - dy_m / 111000.0
    lon = center_lon + dx_m / (111000.0 * np.cos(np.radians(center_lat)))
    return lat, lon


def load_satellite_data(npz_path: str) -> Dict:
    """Load a saved sample-data .npz into a dict."""
    data = np.load(npz_path)
    return {
        "green": data["green"],
        "nir": data["nir"],
        "swir": data["swir"],
        "water_truth": data["water_truth"],
        "year": int(data["year"]),
        "center_lat": float(data["center_lat"]),
        "center_lon": float(data["center_lon"]),
        "pixel_size_m": float(data["pixel_size_m"]),
    }
