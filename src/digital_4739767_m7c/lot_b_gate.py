"""Explicit authorization gate locking all real Santander LOT B training by default (Sections 3, 14-16, 18)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from digital_4739767_m4.orchestrator import sha256_file

from .common import HEX64_RE, assert_disjoint_path

VALID_LOT_B_TASKS: frozenset[str] = frozenset({"B01", "B02", "B03"})


def build_lot_b_authorization_template(
    *,
    lot_a_integrity_report_sha256: str,
    authorized_tasks: list[str] | None = None,
) -> dict[str, Any]:
    """Generate a human-fillable template JSON authorizing specific LOT B tasks after LOT A passes."""
    return {
        "authorization_type": "mission_07_c_lot_b_targeted_training",
        "mission_id": "07-C",
        "approved": False,
        "approver_name": "<SCIENTIFIC_LEAD_NAME>",
        "approved_at_utc": "<YYYY-MM-DDTHH:MM:SSZ>",
        "authorized_tasks": list(authorized_tasks or ["B01", "B02", "B03"]),
        "lot_a_integrity_status": "PASS",
        "lot_a_integrity_report_sha256": lot_a_integrity_report_sha256,
        "isolated_output_policy_acknowledged": True,
        "no_overwrite_of_primary_run_acknowledged": True,
        "notes": "Set approved=true, fill approver_name and approved_at_utc, and restrict authorized_tasks to explicitly approved experiments.",
    }


def validate_lot_b_authorization(
    *,
    requested_task: str,
    unlock_flag: bool,
    authorization_path: Path | None,
    output_dir: Path,
    isolated_cache_dir: Path,
    primary_run_dir: Path | None = None,
    primary_cache_dir: Path | None = None,
    lot_a_integrity_report_path: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed authorization gate for targeted LOT B training on real Santander data."""
    if requested_task not in VALID_LOT_B_TASKS:
        raise ValueError(f"Unsupported LOT B task '{requested_task}'. Must be one of {sorted(VALID_LOT_B_TASKS)}.")

    # Enforce strict filesystem isolation before anything else
    protected = [primary_run_dir, primary_cache_dir]
    assert_disjoint_path(output_dir, protected, label="lot_b_output_dir")
    assert_disjoint_path(isolated_cache_dir, protected, label="lot_b_isolated_cache_dir")

    if not unlock_flag:
        raise PermissionError(
            f"LOT B task '{requested_task}' is LOCKED by default. Explicit --unlock-lot-b-training "
            "and a signed --lot-b-authorization receipt are required after LOT A review."
        )
    if authorization_path is None:
        raise PermissionError(
            f"LOT B task '{requested_task}' requires --lot-b-authorization pointing to a verified authorization JSON."
        )
    apath = Path(authorization_path).resolve()
    if not apath.is_file():
        raise PermissionError(f"LOT B authorization file not found: {apath}")

    try:
        auth = json.loads(apath.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PermissionError(f"Unreadable LOT B authorization JSON: {apath}") from exc

    errors: list[str] = []
    if not isinstance(auth, dict):
        raise PermissionError("LOT B authorization file must contain a JSON object.")
    if auth.get("authorization_type") != "mission_07_c_lot_b_targeted_training":
        errors.append("authorization_type must be 'mission_07_c_lot_b_targeted_training'.")
    if str(auth.get("mission_id", "")) != "07-C":
        errors.append("mission_id must be '07-C'.")
    if auth.get("approved") is not True:
        errors.append("approved must be strictly true.")
    if not str(auth.get("approver_name", "")).strip() or "<" in str(auth.get("approver_name", "")):
        errors.append("approver_name must be filled with a real name.")
    if not str(auth.get("approved_at_utc", "")).strip() or "<" in str(auth.get("approved_at_utc", "")):
        errors.append("approved_at_utc must be filled with an ISO-8601 UTC timestamp.")
    tasks = auth.get("authorized_tasks")
    if not isinstance(tasks, list) or requested_task not in tasks:
        errors.append(f"requested task '{requested_task}' is not listed in authorized_tasks ({tasks!r}).")
    if auth.get("lot_a_integrity_status") != "PASS":
        errors.append("lot_a_integrity_status must be 'PASS'.")
    expected_a01_sha = str(auth.get("lot_a_integrity_report_sha256", ""))
    if not HEX64_RE.match(expected_a01_sha):
        errors.append("lot_a_integrity_report_sha256 must be a valid 64-hex SHA-256.")
    elif lot_a_integrity_report_path is not None:
        rpath = Path(lot_a_integrity_report_path).resolve()
        if not rpath.is_file():
            errors.append(f"Referenced LOT A integrity report not found: {rpath}")
        else:
            actual_sha = sha256_file(rpath)
            if actual_sha != expected_a01_sha:
                errors.append(
                    f"lot_a_integrity_report_sha256 mismatch: receipt has {expected_a01_sha}, actual file has {actual_sha}."
                )
            rep = json.loads(rpath.read_text(encoding="utf-8"))
            if rep.get("status") != "PASS":
                errors.append(f"Referenced LOT A integrity report status is {rep.get('status')!r}, not 'PASS'.")
    if auth.get("isolated_output_policy_acknowledged") is not True:
        errors.append("isolated_output_policy_acknowledged must be true.")
    if auth.get("no_overwrite_of_primary_run_acknowledged") is not True:
        errors.append("no_overwrite_of_primary_run_acknowledged must be true.")

    if errors:
        raise PermissionError("LOT B authorization rejected: " + "; ".join(errors))

    return {
        "status": "AUTHORIZED",
        "requested_task": requested_task,
        "approver_name": str(auth["approver_name"]).strip(),
        "approved_at_utc": str(auth["approved_at_utc"]).strip(),
        "authorized_tasks": list(tasks),
        "lot_a_integrity_report_sha256": expected_a01_sha,
        "authorization_file_sha256": sha256_file(apath),
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
