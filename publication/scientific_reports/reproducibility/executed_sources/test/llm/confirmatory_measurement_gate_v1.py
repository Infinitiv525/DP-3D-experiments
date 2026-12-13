"""Separate one-shot held-out authorization for the confirmatory extension."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from confirmatory_protocol import (canonical, digest, final_plan, identity, read,
                                   require_authorization, search_plan)

ROOT = Path("/mnt/project/perun2601449/dp_llm_cfd")
RUN = ROOT / "results/llm_confirmatory/confirmatory_20261202_run_v1"
RELEASE = ROOT / "results/llm_confirmatory/confirmatory_20261202_release_v1"
MANIFEST = RELEASE / "manifest.json"
DEST = RUN / "final_measurements_v2"

SOURCES = [
    "llm/confirmatory_measurement_gate_v1.py",
    "llm/submit_confirmatory_measurement_v1.py",
    "llm/collect_confirmatory_measurement_v1.py",
    "llm/test_confirmatory_measurement_v1.py",
    "llm/review_failed_measurement_preflight_v1.py",
    "llm/confirmatory_statistics.py",
    "training/measure_confirmatory_accuracy_v1.py",
    "training/train_flowbench_smoke.py",
    "training/fno_model.py",
    "training/flowbench_protocol_metrics.py",
    "training/flowbench_physics.py",
    "scripts/121_confirmatory_measurement.sbatch",
    "confirmatory_extension_20261202_v1/test_measurement_protocol.txt",
]

POLICY = {
    "version": 2,
    "physical_models": 235,
    "logical_references": 455,
    "test_samples": 150,
    "test_geometries": 15,
    "reynolds_per_geometry": 10,
    "accuracy_groups": 5,
    "models_per_accuracy_group": 47,
    "preflight_wall_seconds": 900,
    "accuracy_wall_seconds_per_group": 7200,
    "automatic_retries": False,
    "metrics": ["S", "velocity_error", "pressure_error", "predicted_divergence_rms"],
    "primary_statistics": "exact paired sign-flip over 15 search repeats; four Bonferroni-adjusted LLM-vs-TPE contrasts",
}


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".measurement-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def budget_config(manifest_path, freeze_path):
    return {
        "gpu_seconds_limit": 900000,
        "identity": {
            "user": "lutoke823", "account": "perun2601449",
            "manifest_file_sha256": digest(manifest_path),
            "freeze_file_sha256": digest(freeze_path),
            "phase": "confirmatory_extension",
        },
    }


def load_task(directory):
    envelope = read(Path(directory) / "task.json")
    if identity(envelope["payload"]) != envelope["sha256"]:
        raise ValueError("Task checksum differs")
    return envelope["payload"]


class RestrictedIndices:
    def __init__(self, array, indices):
        self.array = array
        self.allowed = frozenset(indices)

    def __getitem__(self, index):
        if type(index) is not int or index not in self.allowed:
            raise PermissionError("Index outside separately authorized measurement IDs")
        return self.array[index]


def exclusive_claim(path, payload):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(canonical(payload) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def original_gate():
    return require_authorization(
        MANIFEST, RELEASE / "freeze.json", RELEASE / "authorization.json"
    )[0]


def locked_models(manifest):
    catalog_path = RUN / "final_catalog.json"
    catalog = read(catalog_path)
    if catalog.get("status") != "CONFIRMATORY_FINAL_TRAINING_COMPLETE_NOT_TESTED":
        raise ValueError("Untested sealed confirmatory catalog required")
    if catalog.get("test_evaluated") is not False:
        raise ValueError("Catalog already exposes test results")
    searches = [
        read(RUN / "search" / f"{item['method']}_r{item['repeat']}" / "summary.json")
        for item in search_plan(manifest)
    ]
    plan = final_plan(manifest, searches)
    if plan != read(RUN / "final_selection_plan.json"):
        raise ValueError("Locked final selection plan changed")
    if plan["references"] != catalog["references"]:
        raise ValueError("Catalog aliases differ from deterministic final plan")
    if (plan["physical_training_count"], plan["reference_count"]) != (
        POLICY["physical_models"], POLICY["logical_references"]
    ):
        raise ValueError("Unexpected confirmatory final-plan size")

    models = []
    for job in plan["physical_trainings"]:
        entry = catalog["trainings"][job["id"]]
        folder = RUN / "final" / job["id"]
        task = load_task(folder)
        result = entry["result"]
        if (identity(task) != entry["task_sha256"] or task["spec"]["job"] != job
                or task["status"] != "complete" or task["result"] != result):
            raise ValueError("Final task/catalog identity differs")
        checkpoint = Path(result["checkpoint_path"])
        summary = checkpoint.with_name("summary.json")
        if checkpoint != folder / "training/best_model.pt":
            raise ValueError("Checkpoint is outside its final job")
        if digest(checkpoint) != result["checkpoint_sha256"] or digest(summary) != result["summary_sha256"]:
            raise ValueError("Final model or summary hash differs")
        training = read(summary)
        config = training["config"]
        if (training["status"] != "FLOWBENCH_CONFIRMATORY_TRIAL_COMPLETE"
                or training["test_evaluated"] is not False
                or config["seed"] != job["seed"] or config["stage"] != "final"
                or not config["fresh_initialization"] or config.get("initial_checkpoint")
                or len(training["history"]) != 20
                or any(config["training"][key] != value for key, value in job["parameters"].items())
                or any(config["training"][key] != value for key, value in manifest["training"].items())
                or training["split_sha256"] != manifest["split_sha256"]
                or training["normalization_sha256"] != digest(ROOT / manifest["normalization_source_relative"])):
            raise ValueError("Final training recipe differs")
        models.append({
            "id": job["id"], "seed": job["seed"], "parameters": job["parameters"],
            "checkpoint": str(checkpoint), "checkpoint_sha256": result["checkpoint_sha256"],
            "summary": str(summary), "summary_sha256": result["summary_sha256"],
        })
    return catalog, models


def prepare():
    from allocation_budget import PhysicalBudget
    manifest = original_gate()
    catalog, models = locked_models(manifest)
    if DEST.exists():
        raise FileExistsError("Measurement destination already exists; no silent replay")
    split_path = ROOT / manifest["dataset_relative"] / "split.json"
    split = read(split_path)
    if digest(split_path) != manifest["split_sha256"]:
        raise ValueError("Dataset split changed")
    test_ids = sorted(split["indices"]["test"])
    test_groups = {split["geometry_groups"][index] for index in test_ids}
    if len(test_ids) != 150 or len(test_groups) != 15:
        raise ValueError("Unexpected held-out test split")
    if any(sum(split["geometry_groups"][index] == group for index in test_ids) != 10
           for group in test_groups):
        raise ValueError("Held-out geometries are unbalanced")
    validation_ids, seen = [], set()
    for index in sorted(split["indices"]["validation"]):
        group = split["geometry_groups"][index]
        if group not in seen:
            validation_ids.append(index)
            seen.add(group)
    if len(validation_ids) != 15:
        raise ValueError("Validation preflight lacks one case per geometry")

    prior_review_path = RUN / "final_measurements_v1/interrupted_preflight_review.json"
    prior_review = read(prior_review_path)
    if (prior_review.get("status") != "PREFLIGHT_V1_FAILED_BEFORE_AUTHORIZATION_OR_NUMERICAL_ACCESS"
            or prior_review.get("claim_created") is not False
            or prior_review.get("validation_ids_opened") != []
            or prior_review.get("test_ids_opened") != []
            or prior_review.get("test_targets_loaded") is not False
            or prior_review.get("automatic_replay_performed") is not False):
        raise ValueError("Reviewed revision-1 preflight failure evidence differs")

    sources = {str(ROOT / "test" / source): digest(ROOT / "test" / source) for source in SOURCES}
    with PhysicalBudget(RUN / "physical_budget", **budget_config(MANIFEST, RELEASE / "freeze.json")) as ledger:
        if any(row["status"] != "settled" for row in ledger.state["allocations"]):
            raise RuntimeError("All training allocations must settle before measurement lock")
        report = ledger.report()
        required = (POLICY["preflight_wall_seconds"] + 1
                    + POLICY["accuracy_groups"] * (POLICY["accuracy_wall_seconds_per_group"] + 1))
        if required > report["available_gpu_seconds"]:
            raise RuntimeError("Complete one-shot accuracy measurement does not fit physical budget")
        budget_before = {
            "charged_gpu_seconds": report["charged_or_reserved_gpu_seconds"],
            "available_gpu_seconds": report["available_gpu_seconds"],
            "required_full_reservation_gpu_seconds": required,
        }

    payload = {
        "status": "CONFIRMATORY_HELDOUT_MEASUREMENT_AUTHORIZED",
        "policy": POLICY, "sources": sources,
        "catalog_sha256": digest(RUN / "final_catalog.json"),
        "manifest_sha256": digest(MANIFEST),
        "freeze_sha256": digest(RELEASE / "freeze.json"),
        "training_authorization_sha256": digest(RELEASE / "authorization.json"),
        "models": models, "references": catalog["references"],
        "split_sha256": manifest["split_sha256"], "test_ids": test_ids,
        "validation_preflight_ids": validation_ids,
        "normalization_sha256": digest(ROOT / manifest["normalization_source_relative"]),
        "budget_before": budget_before,
        "prior_preflight_review_path": str(prior_review_path),
        "prior_preflight_review_sha256": digest(prior_review_path),
        "consent": {
            "date": "2026-12-03",
            "user_text": "Ano suhlasim",
            "context": "Affirmative reply to the explicit request for one-time opening of the held-out test set and final statistical evaluation. Revision 2 follows a reviewed import-only preflight failure before any validation/test access.",
            "test_execution_approved": True,
            "no_retraining_or_retuning_after_test": True,
            "publish_results_regardless_of_direction": True,
        },
    }
    DEST.mkdir(parents=True, exist_ok=False)
    atomic(DEST / "authorization.json", {"payload": payload, "sha256": identity(payload)})
    for source in sources:
        target = DEST / "sources" / Path(source).relative_to(ROOT / "test")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    print("CONFIRMATORY_HELDOUT_MEASUREMENT_LOCKED", identity(payload), budget_before, flush=True)


def authorized():
    manifest = original_gate()
    envelope = read(DEST / "authorization.json")
    lock = envelope["payload"]
    if identity(lock) != envelope["sha256"] or lock.get("status") != "CONFIRMATORY_HELDOUT_MEASUREMENT_AUTHORIZED":
        raise ValueError("Measurement authorization checksum or status differs")
    if lock["policy"] != POLICY or not lock["consent"]["test_execution_approved"]:
        raise PermissionError("Separate held-out authorization required")
    if (lock["consent"]["user_text"] != "Ano suhlasim"
            or not lock["consent"]["no_retraining_or_retuning_after_test"]
            or digest(MANIFEST) != lock["manifest_sha256"]
            or digest(RELEASE / "freeze.json") != lock["freeze_sha256"]
            or digest(RELEASE / "authorization.json") != lock["training_authorization_sha256"]
            or digest(RUN / "final_catalog.json") != lock["catalog_sha256"]
            or digest(lock["prior_preflight_review_path"]) != lock["prior_preflight_review_sha256"]):
        raise PermissionError("Measurement consent or locked provenance differs")
    if set(lock["sources"]) != {str(ROOT / "test" / source) for source in SOURCES}:
        raise ValueError("Measurement source lock is incomplete")
    for source, expected in lock["sources"].items():
        if digest(source) != expected:
            raise ValueError("Changed measurement source: " + source)
    catalog, models = locked_models(manifest)
    if models != lock["models"] or catalog["references"] != lock["references"]:
        raise ValueError("Locked models or aliases changed")
    data = ROOT / manifest["dataset_relative"]
    split = read(data / "split.json")
    if (digest(data / "split.json") != lock["split_sha256"]
            or sorted(split["indices"]["test"]) != lock["test_ids"]
            or digest(ROOT / manifest["normalization_source_relative"]) != lock["normalization_sha256"]):
        raise ValueError("Test split or normalization identity changed")
    return manifest, lock


def own_allocation(label, seconds):
    from allocation_budget import PhysicalBudget
    with PhysicalBudget(RUN / "physical_budget", **budget_config(MANIFEST, RELEASE / "freeze.json")) as ledger:
        rows = [row for row in ledger.state["allocations"] if row["label"] == label]
        if (len(rows) != 1 or rows[0]["job_id"] != os.environ.get("SLURM_JOB_ID")
                or rows[0]["status"] != "submitted_on_hold" or rows[0]["gpus"] != 1
                or rows[0]["wall_limit_seconds"] != seconds or ledger.report()["overrun_gpu_seconds"]):
            raise PermissionError("Own attached budgeted measurement allocation required")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "verify"])
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    else:
        authorized()
        print("CONFIRMATORY_MEASUREMENT_LOCK_VERIFIED_WITHOUT_TARGET_ACCESS")
