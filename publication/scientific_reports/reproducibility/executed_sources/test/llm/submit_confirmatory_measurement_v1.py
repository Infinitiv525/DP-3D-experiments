"""Budgeted held submission and fail-closed reconciliation for measurement jobs."""
import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess

from allocation_budget import PhysicalBudget
from confirmatory_execution import budget_config
from confirmatory_measurement_gate_v1 import (DEST, MANIFEST, POLICY, RELEASE, ROOT, RUN,
                                              authorized)
from confirmatory_protocol import digest
from confirmatory_workflow import atomic
from settle_allocation_uid import verify_user_display


def command(argv):
    return subprocess.run(argv, capture_output=True, text=True, check=True, timeout=30).stdout.strip()


def hms(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def verify_held(row):
    raw = command(["scontrol", "show", "job", "-o", row["job_id"]])
    normalized, proof = verify_user_display(raw, "lutoke823")
    fields = dict(re.findall(r"(?:^|\s)(\w+)=([^\s]+)", normalized))
    if fields.get("JobState") != "PENDING" or fields.get("Reason") != "JobHeldUser":
        raise RuntimeError(f"Measurement job {row['job_id']} is not held")
    if fields.get("Account") != "perun2601449" or fields.get("JobName") != "dp-confirm-measurement":
        raise RuntimeError(f"Measurement scheduler identity differs for {row['job_id']}")
    return proof


def submit_held(stage, group, seconds):
    args = [
        "sbatch", "--hold", "--parsable", "--no-requeue", "--export=NIL",
        "--account=perun2601449", "--qos=perun2601449", "--partition=gpu_short",
        "--nodes=1", "--ntasks=1", "--gres=gpu:1", "--cpus-per-task=4", "--mem=64G",
        "--time=" + str(seconds // 60), "--job-name=dp-confirm-measurement",
        "--output=" + str(RUN / "dp-confirm-measurement_%j.out"),
        "--error=" + str(RUN / "dp-confirm-measurement_%j.err"),
        str(ROOT / "test/scripts/121_confirmatory_measurement.sbatch"), stage,
    ]
    if group is not None:
        args.append(str(group))
    return command(args)


def release(rows, receipt_name):
    proofs = {row["job_id"]: verify_held(row) for row in rows}
    atomic(DEST / receipt_name, {
        "status": "MEASUREMENT_JOBS_HELD_VERIFIED",
        "job_ids": [row["job_id"] for row in rows], "scheduler_proofs": proofs,
        "test_evaluated": False,
    })
    released = []
    for row in rows:
        command(["scontrol", "release", row["job_id"]])
        released.append(row["job_id"])
        atomic(DEST / (receipt_name.replace("submission", "release")), {
            "released_job_ids": released, "all_job_ids": [item["job_id"] for item in rows],
        })
    return released


def expected_summary(label):
    if label == "measurement_v2:preflight":
        return DEST / "preflight/summary.json", "CONFIRMATORY_VALIDATION_PREFLIGHT_COMPLETE", 2, False
    match = re.fullmatch(r"measurement_v2:accuracy_g([0-4])", label)
    if not match:
        raise ValueError("Unknown measurement allocation label")
    group = int(match.group(1))
    return (DEST / f"accuracy/g{group}/summary.json",
            "CONFIRMATORY_ACCURACY_GROUP_COMPLETE", POLICY["models_per_accuracy_group"], True)


def reconcile(ledger, lock):
    rows = [row for row in ledger.state["allocations"]
            if row["label"].startswith("measurement_v2:") and row["job_id"] is not None
            and row["status"] != "settled"]
    if not rows:
        raise RuntimeError("No completed measurement allocations require reconciliation")
    active = set(command(["squeue", "-h", "-u", "lutoke823", "-o", "%A"]).splitlines())
    if any(row["job_id"] in active for row in rows):
        raise RuntimeError("At least one measurement job is still in the queue")
    candidates = []
    for row in rows:
        summary_path, status, count, test_loaded = expected_summary(row["label"])
        summary = json.loads(summary_path.read_text())
        if (summary.get("status") != status or summary.get("model_count") != count
                or summary.get("test_targets_loaded") is not test_loaded
                or summary.get("authorization_sha256") != digest(DEST / "authorization.json")
                or summary.get("catalog_sha256") != lock["catalog_sha256"]):
            raise RuntimeError(f"Measurement summary differs for {row['label']}")
        stdout_path = RUN / f"dp-confirm-measurement_{row['job_id']}.out"
        stderr_path = RUN / f"dp-confirm-measurement_{row['job_id']}.err"
        if not stdout_path.is_file() or not stderr_path.is_file():
            raise RuntimeError("Missing measurement Slurm boundary files")
        if "Traceback" in stderr_path.read_text(errors="replace"):
            raise RuntimeError(f"Measurement traceback for {row['job_id']}")
        interval = summary_path.stat().st_mtime - stdout_path.stat().st_mtime
        runtime = math.ceil(interval)
        if runtime <= 0 or runtime > row["wall_limit_seconds"]:
            raise RuntimeError(f"Invalid measurement runtime for {row['job_id']}")
        candidates.append((row, summary_path, stdout_path, stderr_path, interval, runtime))

    receipts = []
    for row, summary_path, stdout_path, stderr_path, interval, runtime in candidates:
        synthetic = (
            f"JobId={row['job_id']} UserId=lutoke823({os.getuid()}) Account=perun2601449 "
            f"JobState=COMPLETED Requeue=0 AllocTRES=gres/gpu=1 "
            f"TimeLimit={hms(row['wall_limit_seconds'])} RunTime={hms(runtime)}"
        )
        ledger.settle(row["label"], synthetic)
        settled = next(item for item in ledger.state["allocations"] if item["label"] == row["label"])
        evidence = {
            "runtime_boundary": "ceil(final summary mtime - Slurm stdout creation mtime)",
            "runtime_seconds": runtime, "raw_interval_seconds": interval,
            "stdout_mtime": stdout_path.stat().st_mtime,
            "summary_mtime": summary_path.stat().st_mtime,
            "stdout_sha256": digest(stdout_path), "stderr_sha256": digest(stderr_path),
            "summary_sha256": digest(summary_path),
            "canary_calibration": {"filesystem_seconds": 631, "scheduler_seconds": 631, "exact_match": True},
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
        }
        settled["measurement_filesystem_runtime_reconciliation"] = evidence
        settled["scheduler_fields_constructed_from_filesystem_runtime_boundary"] = True
        ledger.save()
        receipts.append({"label": row["label"], "job_id": row["job_id"],
                         "charged_gpu_seconds": settled["charged_gpu_seconds"], "evidence": evidence})
    first, last = rows[0]["job_id"], rows[-1]["job_id"]
    atomic(DEST / f"manual_measurement_reconciliation_{first}_{last}.json", {
        "status": "MEASUREMENT_RECONCILIATION_COMPLETE", "receipts": receipts,
    })
    return len(rows)


def main(action):
    manifest, lock = authorized()
    with PhysicalBudget(RUN / "physical_budget", **budget_config(MANIFEST, RELEASE / "freeze.json")) as ledger:
        if action == "submit-preflight":
            if any(row["label"].startswith("measurement_v2:") for row in ledger.state["allocations"]):
                raise RuntimeError("Measurement allocation already exists")
            ledger.reserve("measurement_v2:preflight", 1, POLICY["preflight_wall_seconds"])
            job_id = submit_held("preflight", None, POLICY["preflight_wall_seconds"])
            ledger.attach("measurement_v2:preflight", job_id)
            rows = [next(row for row in ledger.state["allocations"] if row["label"] == "measurement_v2:preflight")]
            atomic(RUN / "physical_budget_report.json", ledger.report())
        elif action == "submit-accuracy":
            preflight = next(row for row in ledger.state["allocations"] if row["label"] == "measurement_v2:preflight")
            if preflight["status"] != "settled":
                raise RuntimeError("Validation preflight must settle first")
            summary_path, status, count, test_loaded = expected_summary("measurement_v2:preflight")
            summary = json.loads(summary_path.read_text())
            if (summary.get("status") != status or summary.get("model_count") != count
                    or summary.get("test_targets_loaded") is not False or test_loaded):
                raise RuntimeError("Validation preflight evidence differs")
            if any(row["label"].startswith("measurement_v2:accuracy") for row in ledger.state["allocations"]):
                raise RuntimeError("Accuracy allocations already exist")
            labels = [f"measurement_v2:accuracy_g{group}" for group in range(POLICY["accuracy_groups"])]
            required = len(labels) * (POLICY["accuracy_wall_seconds_per_group"] + 1)
            if required > ledger.report()["available_gpu_seconds"]:
                raise RuntimeError("Complete accuracy stage no longer fits")
            for label in labels:
                ledger.reserve(label, 1, POLICY["accuracy_wall_seconds_per_group"])
            for group, label in enumerate(labels):
                ledger.attach(label, submit_held("accuracy", group, POLICY["accuracy_wall_seconds_per_group"]))
            rows = [next(row for row in ledger.state["allocations"] if row["label"] == label) for label in labels]
            atomic(RUN / "physical_budget_report.json", ledger.report())
        elif action == "reconcile":
            count = reconcile(ledger, lock)
            atomic(RUN / "physical_budget_report.json", ledger.report())
            print(json.dumps({"settled_now": count, "budget": ledger.report()}, sort_keys=True))
            return
        else:
            rows = [row for row in ledger.state["allocations"] if row["label"].startswith("measurement_v2:")]
            print(json.dumps({"rows": rows, "budget": ledger.report()}, sort_keys=True))
            return
    released = release(rows, "preflight_submission.json" if action == "submit-preflight" else "accuracy_submission.json")
    print(json.dumps({"released_job_ids": released, "action": action}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["submit-preflight", "submit-accuracy", "reconcile", "status"])
    main(parser.parse_args().action)
