"""Audit all held-out rows and run the locked confirmatory statistics once."""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from allocation_budget import PhysicalBudget
from confirmatory_execution import budget_config
from confirmatory_measurement_gate_v1 import (DEST, MANIFEST, POLICY, RELEASE, RUN,
                                              authorized)
from confirmatory_protocol import METHODS, digest, read
from confirmatory_statistics import primary_contrasts
from confirmatory_workflow import atomic
from measure_confirmatory_accuracy_v1 import geometry_rows


def close(left, right):
    if not math.isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError("Recomputed held-out numeric summary differs")


def run():
    manifest, lock = authorized()
    model_reports = {}
    total_rows = 0
    group_hashes = {}
    for group in range(POLICY["accuracy_groups"]):
        folder = DEST / "accuracy" / f"g{group}"
        summary_path = folder / "summary.json"
        summary = read(summary_path)
        expected = lock["models"][group::POLICY["accuracy_groups"]]
        expected_ids = {entry["id"] for entry in expected}
        if (summary.get("status") != "CONFIRMATORY_ACCURACY_GROUP_COMPLETE"
                or summary.get("stage") != "accuracy" or summary.get("group") != group
                or summary.get("model_count") != len(expected)
                or set(summary.get("models", {})) != expected_ids
                or summary.get("test_targets_loaded") is not True
                or summary.get("authorization_sha256") != digest(DEST / "authorization.json")
                or summary.get("catalog_sha256") != lock["catalog_sha256"]):
            raise ValueError(f"Accuracy group {group} summary differs")
        group_hashes[str(group)] = digest(summary_path)
        for entry in expected:
            model_folder = folder / entry["id"]
            report = read(model_folder / "summary.json")
            rows = read(model_folder / "test_rows.json")
            geometries = read(model_folder / "geometry_rows.json")
            if report != summary["models"][entry["id"]]:
                raise ValueError("Model/group summary differs")
            if report["checkpoint_sha256"] != entry["checkpoint_sha256"]:
                raise ValueError("Measured checkpoint identity differs")
            if digest(model_folder / "test_rows.json") != report["test_rows_sha256"]:
                raise ValueError("Held-out row hash differs")
            if digest(model_folder / "geometry_rows.json") != report["geometry_rows_sha256"]:
                raise ValueError("Geometry row hash differs")
            if [row["sample"] for row in rows] != lock["test_ids"]:
                raise ValueError("Held-out sample order differs")
            for row in rows:
                if row["velocity_below_epsilon"] or row["pressure_below_epsilon"]:
                    raise ValueError("Degenerate test norm")
                for key in ("velocity_error", "pressure_error", "velocity_norm", "pressure_norm",
                            "predicted_divergence_rms", "reference_divergence_rms"):
                    if not math.isfinite(row[key]) or row[key] < 0:
                        raise ValueError("Invalid held-out numeric value")
            recomputed = geometry_rows(rows)
            if recomputed != geometries or geometries != report["geometry_rows"]:
                raise ValueError("Geometry aggregation differs")
            for metric in ("S", "velocity_error", "pressure_error"):
                close(sum(row[metric] for row in geometries) / 15, report["metrics"][metric])
            model_reports[entry["id"]] = report
            total_rows += len(rows)
    if set(model_reports) != {entry["id"] for entry in lock["models"]}:
        raise ValueError("Physical model measurement set is incomplete")
    if total_rows != POLICY["physical_models"] * POLICY["test_samples"]:
        raise ValueError("Held-out model/sample count differs")

    geometry_ids = [row["geometry"] for row in next(iter(model_reports.values()))["geometry_rows"]]
    tensors = {metric: np.full((6, 15, 15, 5), np.nan, dtype=np.float64)
               for metric in ("S", "velocity_error", "pressure_error")}
    references = []
    final_seeds = manifest["final_training_seeds"]
    for reference in lock["references"]:
        report = model_reports[reference["training_id"]]
        references.append({**reference, "test_metrics": report["metrics"]})
        if reference["method"] == "manual":
            continue
        method_index = METHODS.index(reference["method"])
        repeat_index = reference["repeat"]
        seed_index = final_seeds.index(reference["seed"])
        by_geometry = {row["geometry"]: row for row in report["geometry_rows"]}
        for geometry_index, geometry in enumerate(geometry_ids):
            for metric, tensor in tensors.items():
                tensor[method_index, geometry_index, repeat_index, seed_index] = by_geometry[geometry][metric]
    if any(not np.isfinite(tensor).all() for tensor in tensors.values()):
        raise ValueError("Confirmatory score tensor is incomplete")

    paired = {
        "methods": list(METHODS), "geometries": geometry_ids,
        "search_repeats": list(range(15)), "final_seeds": final_seeds,
        "tensors": {metric: tensor.tolist() for metric, tensor in tensors.items()},
        "references": references,
    }
    statistics = primary_contrasts(tensors["S"])
    atomic(DEST / "paired_scores.json", paired)
    atomic(DEST / "predeclared_statistics.json", statistics)

    with PhysicalBudget(RUN / "physical_budget", **budget_config(MANIFEST, RELEASE / "freeze.json")) as ledger:
        measurement = [row for row in ledger.state["allocations"] if row["label"].startswith("measurement_v2:")]
        if len(measurement) != 6 or any(row["status"] != "settled" for row in measurement):
            raise RuntimeError("All six measurement allocations must settle before statistics")
        budget = ledger.report()
        charges = {row["label"]: row["charged_gpu_seconds"] for row in measurement}

    summary = {
        "status": "CONFIRMATORY_HELDOUT_ACCURACY_AND_STATISTICS_COMPLETE",
        "physical_models": len(model_reports), "logical_references": len(references),
        "test_rows": total_rows, "test_geometries": 15, "reynolds_per_geometry": 10,
        "test_targets_loaded": True,
        "method_mean_S": {method: float(tensors["S"][index].mean())
                          for index, method in enumerate(METHODS)},
        "manual_mean_S": sum(reference["test_metrics"]["S"] for reference in references
                             if reference["method"] == "manual") / 5,
        "significant_familywise_05_count": sum(
            row["significant_familywise_05"] for row in statistics["contrasts"]
        ),
        "group_summary_sha256": group_hashes,
        "paired_scores_sha256": digest(DEST / "paired_scores.json"),
        "predeclared_statistics_sha256": digest(DEST / "predeclared_statistics.json"),
        "authorization_sha256": digest(DEST / "authorization.json"),
        "catalog_sha256": lock["catalog_sha256"],
        "measurement_charged_gpu_seconds": charges,
        "total_confirmatory_charged_gpu_seconds": budget["charged_or_reserved_gpu_seconds"],
        "remaining_confirmatory_gpu_seconds": budget["available_gpu_seconds"],
        "overrun_gpu_seconds": budget["overrun_gpu_seconds"],
        "scope": "Locked FlowBench steady 3-D corrected64 FNO experiment only.",
        "pilot_repeats_included": False,
    }
    atomic(DEST / "summary.json", summary)
    atomic(DEST / "final_verification.json", {
        **summary,
        "statistics": statistics,
        "all_heldout_rows_recomputed": True,
        "all_checkpoint_hashes_locked_before_test": True,
        "no_retraining_or_retuning_after_test": True,
    })
    print(summary, flush=True)


if __name__ == "__main__":
    run()
