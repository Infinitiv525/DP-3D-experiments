"""Run one reviewed missing group with the unchanged frozen measurement worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llm"))
import measure_confirmatory_accuracy_v1 as frozen_worker
from allocation_budget import PhysicalBudget
from confirmatory_measurement_gate_v1 import (DEST, MANIFEST, RELEASE, RUN, authorized,
                                              budget_config)
from confirmatory_protocol import canonical, digest, identity, read


def recovery_authorized(group):
    authorized()
    envelope = read(DEST / "recovery_authorization.json")
    lock = envelope["payload"]
    if identity(lock) != envelope["sha256"] or lock.get("status") != "MISSING_ACCURACY_GROUPS_RECOVERY_AUTHORIZED":
        raise PermissionError("Recovery authorization differs")
    if group not in lock["groups"] or digest(DEST / "authorization.json") != lock["measurement_authorization_sha256"]:
        raise PermissionError("Accuracy group is outside recovery authorization")
    if digest(DEST / "unstarted_accuracy_groups_review.json") != lock["failure_review_sha256"]:
        raise ValueError("Failure review changed")
    if digest(Path(frozen_worker.__file__)) != lock["frozen_worker_sha256"]:
        raise ValueError("Frozen numerical worker changed")
    if digest(Path(__file__)) != lock["recovery_worker_sha256"]:
        raise ValueError("Recovery adapter changed")
    return lock


def own_recovery_allocation(original_label, seconds):
    group = int(original_label.rsplit("g", 1)[1])
    label = f"measurement_recovery_v1:accuracy_g{group}"
    with PhysicalBudget(RUN / "physical_budget", **budget_config(MANIFEST, RELEASE / "freeze.json")) as ledger:
        rows = [row for row in ledger.state["allocations"] if row["label"] == label]
        if (len(rows) != 1 or rows[0]["job_id"] != os.environ.get("SLURM_JOB_ID")
                or rows[0]["status"] != "submitted_on_hold" or rows[0]["gpus"] != 1
                or rows[0]["wall_limit_seconds"] != seconds or ledger.report()["overrun_gpu_seconds"]):
            raise PermissionError("Own attached recovery allocation required")


def main(group):
    recovery_authorized(group)
    frozen_worker.own_allocation = own_recovery_allocation
    frozen_worker.run("accuracy", group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=int, required=True, choices=[1, 2])
    main(parser.parse_args().group)
