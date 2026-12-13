"""One-shot validation preflight and grouped held-out confirmatory accuracy."""
import argparse
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))
from confirmatory_measurement_gate_v1 import (DEST, POLICY, ROOT, RestrictedIndices,
                                              atomic, authorized, exclusive_claim, own_allocation)
from confirmatory_protocol import digest, read


def geometry_rows(rows):
    result = []
    for geometry in sorted({row["geometry"] for row in rows}):
        group = [row for row in rows if row["geometry"] == geometry]
        if len(group) != 10:
            raise ValueError("Exactly ten Reynolds cases per test geometry required")
        values = {key: sum(row[key] for row in group) / 10 for key in (
            "velocity_error", "pressure_error", "predicted_divergence_rms",
            "reference_divergence_rms",
        )}
        result.append({
            "geometry": geometry, "count": 10,
            "S": 0.5 * (values["velocity_error"] + values["pressure_error"]),
            **values,
        })
    if len(result) != 15:
        raise ValueError("Exactly fifteen test geometries required")
    return result


def sample_metrics(prediction, target, physical_input):
    from flowbench_protocol_metrics import fluid_errors
    from flowbench_physics import divergence_values
    if (prediction.shape != target.shape or prediction.ndim != 5
            or prediction.shape[:2] != (1, 4)
            or physical_input.shape != (1, 2, *prediction.shape[-3:])):
        raise ValueError("Single physical sample with four outputs and two inputs required")
    fluid = physical_input[:, :1] > 0
    row = fluid_errors(prediction[0], target[0], fluid[0, 0])
    if row["velocity_below_epsilon"] or row["pressure_below_epsilon"]:
        raise ValueError("Degenerate held-out reference norm")
    row.update(
        predicted_divergence_rms=float(divergence_values(prediction[:, :3], fluid).square().mean().sqrt()),
        reference_divergence_rms=float(divergence_values(target[:, :3], fluid).square().mean().sqrt()),
    )
    return row


def run(stage, group=None):
    manifest, lock = authorized()
    if stage == "preflight":
        if group is not None:
            raise ValueError("Preflight has no group")
        allocation_label = "measurement_v2:preflight"
        wall_seconds = POLICY["preflight_wall_seconds"]
        claim = DEST / "preflight.claim.json"
        out = DEST / "preflight"
    else:
        if type(group) is not int or not 0 <= group < POLICY["accuracy_groups"]:
            raise ValueError("Invalid accuracy group")
        allocation_label = f"measurement_v2:accuracy_g{group}"
        wall_seconds = POLICY["accuracy_wall_seconds_per_group"]
        claim = DEST / f"accuracy_g{group}.claim.json"
        out = DEST / "accuracy" / f"g{group}"
    own_allocation(allocation_label, wall_seconds)
    exclusive_claim(claim, {
        "stage": stage, "group": group, "job_id": os.environ["SLURM_JOB_ID"],
        "authorization_sha256": digest(DEST / "authorization.json"),
        "started_unix": time.time(), "automatic_retry": False,
    })
    out.mkdir(parents=True, exist_ok=False)
    started, cpu_started = time.perf_counter(), time.process_time()

    import numpy as np
    import torch
    from train_flowbench_smoke import SteadyFNO, gauge_target
    from flowbench_protocol_metrics import aggregate_geometry, validate_split

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != manifest["required_gpu_name"]:
        raise ValueError("Locked NVIDIA H200 hardware required")
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,compute_mode", "--format=csv"],
        capture_output=True, text=True, timeout=10, check=True,
    )
    environment = {
        "gpu": torch.cuda.get_device_name(), "gpu_info": gpu.stdout,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "numpy": np.__version__, "python": sys.version,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_threads": 4, "tf32": False, "cudnn_benchmark": False,
    }
    atomic(out / "environment.json", environment)

    data = ROOT / manifest["dataset_relative"]
    split = read(data / "split.json")
    validate_split(split)
    stats = read(ROOT / manifest["normalization_source_relative"])["stats"]
    raw_x = np.load(data / "X_pilot.npy", mmap_mode="r", allow_pickle=False)
    raw_y = np.load(data / "Y_pilot.npy", mmap_mode="r", allow_pickle=False)
    if raw_x.shape != (1000, 2, 64, 64, 64) or raw_y.shape != (1000, 4, 64, 64, 64):
        raise ValueError("Unexpected FlowBench array shape")
    ids = lock["validation_preflight_ids"] if stage == "preflight" else lock["test_ids"]
    x = RestrictedIndices(raw_x, ids)
    y = RestrictedIndices(raw_y, ids)

    def timer():
        if time.perf_counter() - started > wall_seconds - 120:
            raise TimeoutError("Reserved measurement wall budget reached; no automatic replay")

    def tensor(values):
        return torch.tensor(values, dtype=torch.float32, device="cuda").view(1, -1, 1, 1, 1)

    x_mean, x_std = tensor(stats["X"]["mean"]), tensor(stats["X"]["std"])
    y_mean, y_std = tensor(stats["Y"]["mean"]), tensor(stats["Y"]["std"])
    coords = torch.stack(torch.meshgrid(
        *[torch.linspace(0, 1, 64, device="cuda")] * 3, indexing="ij"
    ))[None]

    if stage == "preflight":
        models = [lock["models"][0], lock["models"][-1]]
    else:
        models = lock["models"][group::POLICY["accuracy_groups"]]
        if len(models) != POLICY["models_per_accuracy_group"]:
            raise ValueError("Unbalanced physical-model accuracy groups")
    reports = {}
    with torch.inference_mode():
        for number, entry in enumerate(models):
            timer()
            model_started = time.perf_counter()
            checkpoint = torch.load(entry["checkpoint"], map_location="cpu", weights_only=True)
            source = read(entry["summary"])
            config = checkpoint["config"]["training"]
            if checkpoint["config"] != source["config"] or checkpoint["normalization"] != stats:
                raise ValueError("Checkpoint configuration or normalization differs")
            model = SteadyFNO(config["width"], config["layers"], config["modes"]).cuda().eval()
            model.load_state_dict(checkpoint["model"], strict=True)
            folder = out / entry["id"]
            folder.mkdir(exist_ok=False)
            torch.cuda.reset_peak_memory_stats()
            rows = []
            for index in ids:
                timer()
                raw_input = x[index]
                physical_input = torch.from_numpy(np.array(raw_input, copy=True))[None].cuda()
                target = torch.from_numpy(gauge_target(raw_input, y[index]))[None].cuda()
                prediction = model(torch.cat(((physical_input - x_mean) / x_std, coords), 1)) * y_std + y_mean
                if not torch.isfinite(prediction).all():
                    raise ValueError("Nonfinite model prediction")
                row = sample_metrics(prediction, target, physical_input)
                row.update(sample=index, geometry=split["geometry_groups"][index])
                rows.append(row)
            if stage == "accuracy":
                geometries = geometry_rows(rows)
                metrics = aggregate_geometry(rows)
                atomic(folder / "test_rows.json", rows)
                atomic(folder / "geometry_rows.json", geometries)
                report = {
                    "metrics": metrics, "geometry_rows": geometries,
                    "test_rows_sha256": digest(folder / "test_rows.json"),
                    "geometry_rows_sha256": digest(folder / "geometry_rows.json"),
                }
            else:
                if len(rows) != 15 or any(not np.isfinite(row["velocity_error"]) for row in rows):
                    raise ValueError("Validation preflight metrics are incomplete")
                atomic(folder / "validation_rows.json", rows)
                report = {"validation_rows_sha256": digest(folder / "validation_rows.json")}
            torch.cuda.synchronize()
            report.update({
                "status": "CONFIRMATORY_MODEL_MEASUREMENT_COMPLETE",
                "stage": stage, **entry,
                "elapsed_seconds": time.perf_counter() - model_started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            })
            atomic(folder / "summary.json", report)
            reports[entry["id"]] = report
            atomic(out / "progress.json", {
                "completed": len(reports), "total": len(models), "latest": entry["id"],
            })
            print("MODEL_MEASUREMENT_COMPLETE", stage, number + 1, "/", len(models), entry["id"], flush=True)
            del model, checkpoint
            torch.cuda.empty_cache()

    status = ("CONFIRMATORY_VALIDATION_PREFLIGHT_COMPLETE" if stage == "preflight"
              else "CONFIRMATORY_ACCURACY_GROUP_COMPLETE")
    result = {
        "status": status, "stage": stage, "group": group,
        "model_count": len(models), "models": reports,
        "test_targets_loaded": stage == "accuracy",
        "authorization_sha256": digest(DEST / "authorization.json"),
        "catalog_sha256": lock["catalog_sha256"], "environment": environment,
        "elapsed_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu_started,
        "linux_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    atomic(out / "summary.json", result)
    print(status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["preflight", "accuracy"])
    parser.add_argument("--group", type=int)
    args = parser.parse_args()
    run(args.stage, args.group)
