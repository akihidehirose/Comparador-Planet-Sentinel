"""Compare a high-resolution Planet mask with a georeferenced Sentinel mask."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Alinha dados Planet a grade Sentinel e calcula diferenca percentual, "
            "matriz de confusao, precisao, revocacao, F1 e IoU."
        )
    )
    planet = parser.add_mutually_exclusive_group(required=True)
    planet.add_argument(
        "--planet-mask",
        help="GeoTIFF binario revisado: 0=nao exposto, valor positivo=exposto.",
    )
    planet.add_argument(
        "--planet-image",
        help="GeoTIFF Planet multibanda; gera apenas candidato de baixa cobertura por NDVI.",
    )
    parser.add_argument("--sentinel-mask", required=True, help="GeoTIFF Sentinel georreferenciado.")
    parser.add_argument("--output", required=True, help="Arquivo JSON de metricas.")
    parser.add_argument(
        "--output-fraction",
        help="GeoTIFF opcional com a fracao Planet positiva dentro de cada pixel Sentinel.",
    )
    parser.add_argument("--red-band", type=int, default=3, help="Banda vermelha Planet (padrao: 3).")
    parser.add_argument("--nir-band", type=int, default=4, help="Banda NIR Planet (padrao: 4).")
    parser.add_argument(
        "--ndvi-threshold",
        type=float,
        default=0.28,
        help="NDVI maximo para candidato de baixa cobertura (padrao: 0.28).",
    )
    parser.add_argument(
        "--planet-fraction-threshold",
        type=float,
        default=0.5,
        help="Fracao minima do pixel Sentinel coberta pela classe Planet (padrao: 0.5).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 <= args.planet_fraction_threshold <= 1:
        raise ValueError("--planet-fraction-threshold deve estar entre 0 e 1.")

    if args.planet_mask:
        planet_path = args.planet_mask
        planet_kind = "reviewed_exposed_soil_mask"
        with rasterio.open(planet_path) as source:
            planet_positive, planet_valid = read_binary_mask(source)
            source_transform = source.transform
            source_crs = source.crs
    else:
        planet_path = args.planet_image
        planet_kind = "low_vegetation_candidate_ndvi"
        with rasterio.open(planet_path) as source:
            planet_positive, planet_valid = classify_low_ndvi(
                source, args.red_band, args.nir_band, args.ndvi_threshold
            )
            source_transform = source.transform
            source_crs = source.crs

    if source_crs is None:
        raise ValueError("O arquivo Planet precisa ter um CRS georreferenciado.")

    with rasterio.open(args.sentinel_mask) as sentinel:
        if sentinel.crs is None:
            raise ValueError("A mascara Sentinel precisa ter um CRS georreferenciado.")
        sentinel_positive, sentinel_valid = read_binary_mask(sentinel)
        planet_fraction, planet_coverage = aggregate_to_reference(
            planet_positive,
            planet_valid,
            source_transform,
            source_crs,
            sentinel.shape,
            sentinel.transform,
            sentinel.crs,
        )
        common_valid = sentinel_valid & (planet_coverage > 0.99)
        planet_on_sentinel = planet_fraction >= args.planet_fraction_threshold
        metrics = calculate_metrics(planet_on_sentinel, sentinel_positive, common_valid)
        metadata = {
            "planet_file": str(Path(planet_path)),
            "sentinel_file": str(Path(args.sentinel_mask)),
            "planet_input_type": planet_kind,
            "comparison_grid": "sentinel",
            "planet_fraction_threshold": args.planet_fraction_threshold,
            "ndvi_threshold": args.ndvi_threshold if args.planet_image else None,
            "red_band": args.red_band if args.planet_image else None,
            "nir_band": args.nir_band if args.planet_image else None,
            "sentinel_crs": str(sentinel.crs),
            "sentinel_width": sentinel.width,
            "sentinel_height": sentinel.height,
        }
        if args.output_fraction:
            write_fraction_raster(args.output_fraction, planet_fraction, planet_coverage, sentinel)

    result = {**metadata, **metrics}
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def read_binary_mask(dataset):
    data = dataset.read(1, masked=True)
    valid = ~np.ma.getmaskarray(data)
    positive = np.asarray(data.filled(0), dtype=np.float32) > 0
    return positive, valid


def classify_low_ndvi(dataset, red_band, nir_band, threshold):
    if red_band < 1 or nir_band < 1 or max(red_band, nir_band) > dataset.count:
        raise ValueError(
            f"Bandas invalidas para arquivo com {dataset.count} banda(s): "
            f"red={red_band}, nir={nir_band}."
        )
    red = dataset.read(red_band, masked=True).astype(np.float32)
    nir = dataset.read(nir_band, masked=True).astype(np.float32)
    valid = ~(np.ma.getmaskarray(red) | np.ma.getmaskarray(nir))
    denominator = nir.filled(0) + red.filled(0)
    valid &= np.isfinite(denominator) & (np.abs(denominator) > 1e-8)
    ndvi = np.zeros(dataset.shape, dtype=np.float32)
    np.divide(
        nir.filled(0) - red.filled(0),
        denominator,
        out=ndvi,
        where=valid,
    )
    return ndvi < threshold, valid


def aggregate_to_reference(
    source_positive,
    source_valid,
    source_transform,
    source_crs,
    reference_shape,
    reference_transform,
    reference_crs,
):
    weighted_positive = source_positive.astype(np.float32) * source_valid.astype(np.float32)
    positive_fraction = np.zeros(reference_shape, dtype=np.float32)
    valid_fraction = np.zeros(reference_shape, dtype=np.float32)
    common = {
        "src_transform": source_transform,
        "src_crs": source_crs,
        "dst_transform": reference_transform,
        "dst_crs": reference_crs,
        "resampling": Resampling.average,
    }
    reproject(weighted_positive, positive_fraction, **common)
    reproject(source_valid.astype(np.float32), valid_fraction, **common)
    np.divide(
        positive_fraction,
        valid_fraction,
        out=positive_fraction,
        where=valid_fraction > 0,
    )
    return positive_fraction, valid_fraction


def calculate_metrics(planet_positive, sentinel_positive, valid):
    planet = np.asarray(planet_positive, dtype=bool)[valid]
    sentinel = np.asarray(sentinel_positive, dtype=bool)[valid]
    if planet.size == 0:
        raise ValueError("As imagens nao possuem area valida sobreposta.")

    true_positive = int(np.count_nonzero(planet & sentinel))
    true_negative = int(np.count_nonzero(~planet & ~sentinel))
    false_positive = int(np.count_nonzero(planet & ~sentinel))
    false_negative = int(np.count_nonzero(~planet & sentinel))
    total = int(planet.size)
    precision = safe_ratio(true_positive, true_positive + false_positive)
    recall = safe_ratio(true_positive, true_positive + false_negative)
    return {
        "valid_comparison_pixels": total,
        "planet_positive_pixels": int(np.count_nonzero(planet)),
        "sentinel_positive_pixels": int(np.count_nonzero(sentinel)),
        "planet_positive_percent": round(np.mean(planet) * 100, 2),
        "sentinel_positive_percent": round(np.mean(sentinel) * 100, 2),
        "difference_percentage_points": round((np.mean(planet) - np.mean(sentinel)) * 100, 2),
        "confusion_matrix": {
            "true_positive": true_positive,
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
        },
        "agreement_percent": round((true_positive + true_negative) / total * 100, 2),
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1_score": (
            round(2 * precision * recall / (precision + recall), 4)
            if precision is not None and recall is not None and precision + recall
            else None
        ),
        "intersection_over_union": round(
            safe_ratio(true_positive, true_positive + false_positive + false_negative) or 0,
            4,
        ),
        "reference_for_metrics": "sentinel_mask",
        "warning": (
            "Metricas medem concordancia com a mascara Sentinel, nao acuracia absoluta. "
            "No modo NDVI, Planet representa baixa cobertura vegetal e pode incluir pastagem seca."
        ),
    }


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def write_fraction_raster(path, fraction, coverage, reference):
    profile = reference.profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=-9999.0,
        compress="deflate",
    )
    output = fraction.astype(np.float32)
    output[coverage <= 0] = profile["nodata"]
    with rasterio.open(path, "w", **profile) as target:
        target.write(output, 1)


if __name__ == "__main__":
    main()
