"""Run manifests for multi-model live runs and `--resume MANIFEST`."""

import contextlib
import json
import os
import tempfile

from . import state as state_mod
from .utils import UserError

MANIFEST_TYPE = "run_manifest"


def is_manifest(path):
    """True when `path` names a JSON run manifest (not a `.jsonl` state file)."""
    return bool(path) and path.endswith(".json")


def manifest_path(states_dir, state_file, run_started):
    """Planned manifest path: `<stem>.manifest.json` next to `--state-file`, else `<states>/<stamp>_run.json`."""
    if state_file:
        stem, _ = os.path.splitext(state_file)
        return stem + ".manifest.json"
    return os.path.join(states_dir, run_started.strftime("%Y%m%d_%H%M%S") + "_run.json")


def target_state_path(mf_path, entry):
    """Resolve a target entry's `state_file` relative to the manifest's directory."""
    sp = entry["state_file"]
    if os.path.isabs(sp):
        return sp
    return os.path.join(os.path.dirname(os.path.abspath(mf_path)), sp)


def _stored_state_path(mf_path, sp):
    """Store basename when the state file sits next to the manifest, else the path as given."""
    if os.path.dirname(os.path.abspath(sp)) == os.path.dirname(os.path.abspath(mf_path)):
        return os.path.basename(sp)
    return sp


def entry_group(entry):
    """What names one served model in a manifest entry: its passes (`--repeat`) share it."""
    return entry.get("backend"), entry["model"], entry.get("endpoint")


def entry_pass(entry):
    """The 1-based pass an entry stands for, None when its run was not a `--repeat` run (older manifests too)."""
    rep = entry.get("repeat") or {}
    return rep.get("index") if rep.get("of", 1) > 1 else None


def make_manifest(mode, targets, planned_paths, cmdline, request_settings, selection, preset,
                  fixture_path, started_at, mf_path):
    """Build the initial run-manifest dict for a multi-model live run: one entry per (model, pass) in `targets`
    (a pass of a `--repeat` run is its target copy carrying `repeat`), each naming the file written."""
    fixture = None
    if fixture_path:
        sha = state_mod.file_sha256(fixture_path) if os.path.exists(fixture_path) else None
        fixture = {"file": os.path.basename(fixture_path), "sha256": sha}
    entries = []
    for t, sp in zip(targets, planned_paths):
        url = t.get("url", "")
        ep = url[:-len("/chat/completions")] if url.endswith("/chat/completions") else url
        entry = {
            "backend": t["backend"],
            "model": t["name"],
            "endpoint": ep,
            "state_file": _stored_state_path(mf_path, sp),
            "status": "pending",
        }
        if t.get("repeat"):
            entry["repeat"] = dict(t["repeat"])
        entries.append(entry)
    data = {
        "type": MANIFEST_TYPE,
        "schema": state_mod.SCHEMA,
        "started_at": started_at,
        "suite": mode,
        "fixture": fixture,
        "request": dict(request_settings),
        "argv": state_mod.sanitize_argv(cmdline),
        "targets": entries,
    }
    if selection:
        data["selection"] = selection
    if preset:
        data["preset"] = preset
    return data


def write_manifest(path, data):
    """Write `data` to `path` atomically (temp file in the same folder + `os.replace`)."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".manifest.", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def load_manifest(path):
    """Read and validate a run manifest; raises `UserError` on I/O or format errors."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        msg = e.strerror if isinstance(e, OSError) and e.strerror else e
        raise UserError("cannot read run manifest %s: %s" % (path, msg))
    if not isinstance(data, dict) or data.get("type") != MANIFEST_TYPE or not isinstance(data.get("targets"), list):
        raise UserError("%s is not a valid run manifest" % path)
    return data


def update_status(path, data, index, status):
    """Update one target's status in `data` and atomically persist `path`."""
    data["targets"][index]["status"] = status
    write_manifest(path, data)
