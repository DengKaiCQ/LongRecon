"""Write optional DMPE sequence and per-frame TXT reports."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory


def write_frame_report(stream, frame_id, score):
    pred_pixels = score.pred_pixels
    reference_pixels = score.reference_pixels
    rmse = math.sqrt(score.squared_error / pred_pixels) if pred_pixels else math.nan
    delta = score.delta_1_passed_pixels / pred_pixels if pred_pixels else math.nan
    coverage = 100 * pred_pixels / reference_pixels if reference_pixels else math.nan
    stream.write(
        f"{frame_id}\t{rmse:.17g}\t{pred_pixels}\t{delta:.17g}\t"
        f"{score.delta_1_passed_pixels}\t{reference_pixels}\t{coverage:.17g}\n"
    )


def write_reports(path, evaluate):
    path.parent.mkdir(parents=True, exist_ok=True)
    per_frame_name = f"{path.stem.removesuffix('_summary')}_per_frame.txt"
    with TemporaryDirectory(prefix=".dmpe-", dir=path.parent) as staging:
        frames = Path(staging) / per_frame_name
        summary = Path(staging) / path.name
        with frames.open("w", encoding="utf-8") as frame_report:
            frame_report.write(
                "# frame_id\tdmpe_rmse_m\tpred_pixels\tdmpe_delta_1\tdelta_1_passed_pixels\treference_pixels\tdmpe_coverage_pct\n"
            )
            result = evaluate(frame_report)
        rmse = result['dmpe_rmse_m'] if result['dmpe_rmse_m'] is not None else math.nan
        delta = result['dmpe_delta_1'] if result['dmpe_delta_1'] is not None else math.nan
        summary.write_text(
            "# dmpe_rmse_m\tpred_pixels\tdmpe_delta_1\tdelta_1_passed_pixels\treference_pixels\tdmpe_coverage_pct\n"
            f"{rmse:.17g}\t{result['pred_pixels']}\t{delta:.17g}\t"
            f"{result['delta_1_passed_pixels']}\t{result['reference_pixels']}\t{result['dmpe_coverage_pct']:.17g}\n",
            encoding="utf-8",
        )
        frames.replace(path.parent / frames.name)
        summary.replace(path)
    return result
