"""Append-only log for every test-split run. Spec section 9."""

import json
import hashlib
import os
import re
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
import fcntl

REPO_ROOT = Path(__file__).resolve().parents[3]
LOG_PATH = REPO_ROOT / "docs" / "test_run_log.jsonl"


def _git_state():
    try:
        commit = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.PIPE).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True, stderr=subprocess.PIPE).strip())
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Cannot record a test run without a readable Git commit") from exc
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit):
        raise RuntimeError("Git did not return a full commit hash")
    return commit, dirty


def log_test_run(reason, config, extra=None, *, log_path=None):
    """Durably append provenance *before* the caller opens any test data.

    This records intent, not approval or successful completion. The caller must
    stop if logging fails. ``log_path`` permits isolated logger tests; production
    callers use the repository's default append-only log. A dirty-tree marker
    warns that the commit alone does not identify uncommitted source changes.
    """
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("A nonempty test-run reason is required")
    if not isinstance(config, Mapping) or not config:
        raise ValueError("A nonempty concrete configuration mapping is required")
    if extra is not None and not isinstance(extra, Mapping):
        raise ValueError("extra must be a mapping")
    # Snapshot configuration, reject non-JSON and nonfinite values before I/O.
    cfg_json = json.dumps(dict(config), sort_keys=True, separators=(",", ":"), allow_nan=False)
    extra_json = json.dumps(dict(extra) if extra is not None else {}, sort_keys=True, allow_nan=False)
    commit, dirty = _git_state()
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
             "reason": reason.strip(), "config": json.loads(cfg_json), "commit": commit,
             "git_dirty": dirty, "config_sha256": hashlib.sha256(cfg_json.encode()).hexdigest(),
             "extra": json.loads(extra_json)}
    path = Path(log_path) if log_path is not None else LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return entry
