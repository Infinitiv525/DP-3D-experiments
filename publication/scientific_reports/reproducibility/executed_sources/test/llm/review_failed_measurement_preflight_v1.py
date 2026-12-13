"""Close the pre-authorization v1 preflight import failure without replay."""
import json
import math
import os
from datetime import datetime, timezone
import subprocess

from allocation_budget import PhysicalBudget
from confirmatory_measurement_gate_v1 import (DEST, MANIFEST, RELEASE, RUN, atomic,
                                              authorized, budget_config)
from confirmatory_protocol import digest


def hms(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def main():
    _, lock = authorized()
    if subprocess.run(["squeue", "-h", "-j", "198403"], capture_output=True, text=True, check=True).stdout.strip():
        raise RuntimeError("Failed preflight job is still visible")
    stdout = RUN / "dp-confirm-measurement_198403.out"
    stderr = RUN / "dp-confirm-measurement_198403.err"
    error = stderr.read_text(errors="replace")
    expected = "ModuleNotFoundError: No module named 'psutil'"
    if (not stdout.is_file() or stdout.stat().st_size != 0 or expected not in error
            or (DEST / "preflight.claim.json").exists() or (DEST / "preflight").exists()):
        raise RuntimeError("Preflight failure evidence differs or numerical access began")
    runtime = math.ceil(max(stdout.stat().st_mtime, stderr.stat().st_mtime) - stdout.stat().st_mtime)
    runtime = max(1, runtime)
    with PhysicalBudget(RUN / "physical_budget", **budget_config(MANIFEST, RELEASE / "freeze.json")) as ledger:
        row = next(item for item in ledger.state["allocations"] if item["label"] == "measurement:preflight")
        if row["job_id"] != "198403" or row["status"] != "submitted_on_hold":
            raise RuntimeError("Failed preflight allocation differs")
        synthetic = (
            f"JobId={row['job_id']} UserId=lutoke823({os.getuid()}) Account=perun2601449 "
            f"JobState=FAILED Requeue=0 AllocTRES=gres/gpu=1 "
            f"TimeLimit={hms(row['wall_limit_seconds'])} RunTime={hms(runtime)}"
        )
        ledger.settle(row["label"], synthetic)
        review = {
            "status": "PREFLIGHT_V1_FAILED_BEFORE_AUTHORIZATION_OR_NUMERICAL_ACCESS",
            "job_id": row["job_id"], "runtime_seconds": runtime,
            "error": expected, "stdout_sha256": digest(stdout), "stderr_sha256": digest(stderr),
            "authorization_sha256": digest(DEST / "authorization.json"),
            "claim_created": False, "preflight_output_directory_created": False,
            "validation_ids_opened": [], "test_ids_opened": [], "test_targets_loaded": False,
            "automatic_replay_performed": False,
            "reviewed_fix": "Remove unused confirmatory_workflow import from numerical worker; use gate atomic writer.",
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
        }
        row["failed_preflight_review"] = review
        ledger.save()
        atomic(DEST / "interrupted_preflight_review.json", review)
        atomic(RUN / "physical_budget_report.json", ledger.report())
    print(json.dumps(review, sort_keys=True))


if __name__ == "__main__":
    main()
