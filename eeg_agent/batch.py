"""Preview and run the same continuous recordings with a durable per-file manifest."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

from .reproducibility import (
    fingerprint_paths,
    json_write_atomic,
    operation_lock,
    sha256_file,
    source_paths,
)
from .schema import BatchArgs, PreprocessArgs
from .science import review_preprocessing
from .qc_policy import evaluate_tool

_ARTIFACTS = (
    "output_npz",
    "provenance_json",
    "output_metadata_json",
    "quality_comparison_json",
    "quality_comparison_csv",
    "quality_comparison_html",
)
_STALE = "Batch snapshot expired. Preview the directory and confirm the new inputs and settings."


class _OutsideRoot(ValueError):
    """An unsafe path invalidates the batch, even if other inputs are valid."""


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _output_path(tools, path):
    if not Path(path).resolve().is_relative_to(tools.output_root):
        raise ValueError("Batch artifact outside the permitted output root.")
    return Path(path)


def _candidates(tools, root, recursive):
    """Prune the output tree before traversal. Resolve junctions and avoid cycles."""
    from .tools import SUPPORTED_RAW

    directories = [root]
    visited = set()
    files = set()
    while directories:
        directory = directories.pop()
        if directory in visited:
            continue
        visited.add(directory)
        for entry in directory.iterdir():
            if not entry.is_dir() and entry.suffix.lower() not in SUPPORTED_RAW:
                continue
            path = entry.resolve(strict=True)
            if path.is_relative_to(tools.output_root):
                continue
            if not path.is_relative_to(root):
                raise ValueError(f"Input outside the selected dataset root: {entry}")
            if path.is_dir():
                if recursive:
                    directories.append(path)
            elif path.is_file() and path.suffix.lower() in SUPPORTED_RAW:
                files.add(path)
    return sorted(files)


def _bundle_paths(tools, path, root, params):
    source = path.resolve(strict=True)
    if not source.is_relative_to(root) or source.is_relative_to(tools.output_root):
        raise _OutsideRoot("Input must be inside the selected dataset root, outside the output root.")
    if source.stat().st_size > tools.max_source_mb * 1024**2:
        raise ValueError(f"Input exceeds configured {tools.max_source_mb} MB limit.")
    # The recording and its format companions must belong to the selected tree.
    # An explicitly chosen events table may live elsewhere in the data root.
    paths = source_paths(source)
    if any(not item.is_relative_to(root) for item in paths):
        raise _OutsideRoot("EEG source companion outside the selected dataset root.")
    if params["events_tsv"]:
        paths.append(tools._resolve(params["events_tsv"], output_allowed=False, suffix={".tsv"}))
    if any(item.is_relative_to(tools.output_root) for item in paths):
        raise _OutsideRoot("Batch inputs and companions must be outside the output root.")
    if any(item.stat().st_size > tools.max_source_mb * 1024**2 for item in paths[1:]):
        raise ValueError(f"Companion exceeds configured {tools.max_source_mb} MB limit.")
    return paths


def _fingerprint(proof):
    bundle = [(item["path"], item["size_bytes"], item["sha256"]) for item in proof]
    return {
        "source": bundle[0][0],
        "format": Path(bundle[0][0]).suffix.lower()[1:],
        "size_bytes": bundle[0][1],
        "source_sha256": bundle[0][2],
        "bundle_sha256": _digest(bundle),
    }


def _inspect_continuous(tools, paths, params, limit):
    source = paths[0]
    if source.suffix.lower() in (".npz", ".npy"):
        from .preview import inspect_numeric

        info = inspect_numeric(
            tools,
            source,
            input_sfreq=params["input_sfreq"],
            input_channels=params["input_channels"],
            max_uncompressed_bytes=limit,
        )
        if info["kind"] != "continuous":
            raise ValueError("Already windowed NPZ. Select a continuous recording for preprocessing.")
    elif source.suffix.lower() in {".mat", ".raw"}:
        # A MATLAB EEG struct may store the samples and rate inside the struct.
        inputs = {key: params[key] for key in ("input_sfreq", "input_channels", "mat_unit")}
        tools.invoke("inspect_eeg", {"source": str(source), **inputs})
    else:
        import mne

        raw = mne.io.read_raw(source, preload=False, verbose="ERROR")
        try:
            if any(name and Path(name).resolve() not in paths for name in raw.filenames):
                raise ValueError("Untracked recording companion. Export a self-contained recording.")
        finally:
            raw.close()


def preview_batch(
    tools,
    *,
    source_dir: str,
    preprocessing: dict,
    recursive: bool = True,
    max_files: int = 1000,
    continue_on_error: bool = True,
) -> dict:
    """Validate parameters and fingerprint the eligible inputs without producing outputs."""
    from eeg_universal import PREPROCESS_VERSION

    args = BatchArgs(
        source_dir=str(source_dir),
        preprocessing=preprocessing,
        recursive=recursive,
        max_files=max_files,
        continue_on_error=continue_on_error,
    )
    if not args.source_dir.strip():
        raise ValueError("Select an explicit source_dir to preview a batch.")
    root = Path(args.source_dir).expanduser().resolve(strict=True)
    if (
        not root.is_dir()
        or not root.is_relative_to(tools.data_root)
        or root.is_relative_to(tools.output_root)
    ):
        raise ValueError("Dataset directory must be inside the data root and outside the output root.")
    if "source" in args.preprocessing:
        raise ValueError("Batch preprocessing cannot override source. Select source_dir instead.")
    params = PreprocessArgs(source=str(root), **args.preprocessing).model_dump(exclude={"source"})
    review = review_preprocessing(params, input_sfreq=params["input_sfreq"])
    if review.errors:
        raise ValueError(" ".join(review.errors))
    if params["events_tsv"]:
        events = tools._resolve(params["events_tsv"], output_allowed=False, suffix={".tsv"})
        if events.is_relative_to(tools.output_root):
            raise ValueError("Events must be outside the output root.")
        params["events_tsv"] = str(events)

    files, skipped = [], []
    limit = int(tools.max_source_mb * 1024**2)
    for path in _candidates(tools, root, args.recursive):
        try:
            paths = _bundle_paths(tools, path, root, params)
            _inspect_continuous(tools, paths, params, limit)
        except _OutsideRoot:
            raise
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            EOFError,
            IndexError,
            AttributeError,
        ) as exc:
            skipped.append({"source": str(path), "reason": str(exc) or type(exc).__name__})
            if isinstance(exc.__cause__, (BadZipFile, EOFError)):
                skipped[-1]["qc_unavailable"] = True
            continue
        if len(files) >= args.max_files:
            raise ValueError(
                f"Continuous inputs exceed max_files={args.max_files}. Narrow the dataset selection."
            )
        files.append(_fingerprint(fingerprint_paths(paths)))

    settings = {
        "dataset_root": str(root),
        "preprocessing": params,
        "recursive": args.recursive,
        "max_files": args.max_files,
        "continue_on_error": args.continue_on_error,
        "preprocess_version": PREPROCESS_VERSION,
    }
    snapshot = _digest(
        {
            **settings,
            "files": files,
            "skipped": skipped,
            "data_root": str(tools.data_root),
            "output_root": str(tools.output_root),
        }
    )
    job_id = snapshot[:24]
    manifest = _output_path(tools, tools.output_root / "batches" / f"batch_{job_id}.json")
    return {
        **settings,
        "job_id": job_id,
        "snapshot": snapshot,
        "manifest_json": str(manifest),
        "files": files,
        "n_files_discovered": len(files),
        "skipped": skipped,
        "warnings": list(review.warnings),
    }


def _artifact_fingerprint(tools, entry):
    """Protect all output paths and bytes when a retry skips completed work."""
    artifacts = {}
    for key in _ARTIFACTS:
        path = entry.get(key)
        if not path and key not in ("output_npz", "provenance_json"):
            continue
        if not path or not _output_path(tools, path).is_file():
            raise ValueError(f"Missing {key}. Run the full batch to restore missing artifacts.")
        artifacts[key] = (str(path), sha256_file(path))
    return _digest(artifacts)


def _initial_entries(tools, plan, manifest, retry_failed):
    entries = {
        row["source"]: {
            "status": "pending",
            "source_sha256": row["source_sha256"],
            "bundle_sha256": row["bundle_sha256"],
        }
        for row in plan["files"]
    }
    for row in plan["skipped"]:
        if row.get("qc_unavailable"):
            entries[row["source"]] = {
                "status": "requires_review", "qc": {"status": "unavailable"},
                "error": row["reason"], "source_sha256": None, "bundle_sha256": None,
            }
    if not retry_failed:
        return entries
    if not manifest.is_file():
        raise ValueError(
            "No matching batch manifest. Restore the original snapshot or start a new batch."
        )
    invalid = "Invalid batch manifest. Preview the directory and start a new batch."
    try:
        previous = json.loads(manifest.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(invalid) from exc
    if not isinstance(previous, dict) or not isinstance(previous.get("files"), dict):
        raise ValueError(invalid)  # noqa: TRY004 - malformed manifest on disk
    saved = previous["files"]
    if previous.get("snapshot") != plan["snapshot"] or saved.keys() != entries.keys():
        raise ValueError(_STALE)
    for source, expected in entries.items():
        entry = saved[source]
        if (
            not isinstance(entry, dict)
            or entry.get("status") not in ("completed", "failed", "pending", "requires_review")
            or entry.get("source_sha256") != expected["source_sha256"]
            or entry.get("bundle_sha256") != expected["bundle_sha256"]
        ):
            raise ValueError(invalid)
        if entry["status"] == "completed":
            if _artifact_fingerprint(tools, entry) != entry.get("artifacts_sha256"):
                raise ValueError(
                    "Changed batch artifact. Run the full batch to restore damaged artifacts."
                )
            entries[source] = entry
    return entries


def _run_file(tools, row, plan):
    source = Path(row["source"])
    params = plan["preprocessing"]

    def verify():
        paths = _bundle_paths(tools, source, Path(plan["dataset_root"]), params)
        proof = fingerprint_paths(paths)
        if _fingerprint(proof) != row:
            raise ValueError(_STALE)
        return proof

    # A later recording may change while an earlier one is being processed.
    approved = verify()
    inputs = {k: params[k] for k in ("input_sfreq", "input_channels", "mat_unit", "input_unit") if params.get(k) is not None}
    try:
        qc = tools.invoke("assess_eeg_quality", {"source": str(source), **inputs, "max_windows": 16, "max_raw_seconds": 20})
    except OSError:
        raise  # operational failure follows the retry/early-stop policy
    except Exception as exc:
        qc = {"status": "unavailable", "error": str(exc)}
    decision = evaluate_tool("preprocess_eeg", params, qc)
    summary = {k: qc[k] for k in ("status", "flagged_channels", "error") if k in qc}
    summary["issues"] = sorted({issue for ch in qc.get("channels", []) for issue in ch.get("issues", [])})
    if qc.get("missing_fraction", 0):
        summary["issues"].append("non_finite")
    verify()
    if decision.action != "allow":
        return {"status": "requires_review" if decision.action == "review" else "failed",
                "qc": summary, "error": decision.reason}
    result = tools.invoke("preprocess_eeg", {"source": str(source), **params}, input_proof=approved)
    verify()
    return {
        "status": "completed", "qc": summary,
        **{key: result.get(key) for key in _ARTIFACTS},
        "output_sha256": (result.get("artifact_sha256") or {}).get("output_npz"),
        "artifacts_sha256": _artifact_fingerprint(tools, result),
        "qc_comparison_status": result.get("qc_comparison_status"),
        "cache_hit": result["cache_hit"],
    }


def batch_outcome(manifest: dict) -> dict:
    """Summarize a complete archive, including pre-0.6 manifests without timing.

    Only emit fixed keys and aggregate numbers. Never copy a path, free-form
    error, channel name, snapshot or an arbitrary QC label into a handoff.
    """
    counts = dict.fromkeys(("completed", "failed", "pending", "requires_review"), 0)
    issues = {}
    for row in manifest["files"].values():
        status = row["status"]
        counts[status] += 1
        if status == "requires_review":
            flags = (row.get("qc") or {}).get("issues", [])
            for flag in ("flat_or_low_variance", "high_amplitude", "line_noise", "non_finite"):
                if flag in flags:
                    issues[flag] = issues.get(flag, 0) + 1
    counts["skipped"] = len(manifest.get("skipped", []))
    outcome = {"counts": counts, "review_issues": issues}
    for field in ("retained", "elapsed_ms"):
        value = manifest.get(field)
        outcome[field] = value if type(value) is int and value >= 0 else None
    return outcome


def _execute(tools, plan, manifest, batch_meta, retry_failed, progress):
    from .quality_reports import BATCH_SCHEMA

    started = time.monotonic()
    entries = _initial_entries(tools, plan, manifest, retry_failed)
    counts = {
        status: sum(entry["status"] == status for entry in entries.values())
        for status in ("completed", "failed", "pending", "requires_review")
    }
    if not counts["requires_review"]:
        del counts["requires_review"]  # preserve the v0.4.2 manifest when no file is flagged
    # Unreadable archives appear once, as review entries rather than duplicate skips.
    plan = {**plan, "skipped": [row for row in plan["skipped"] if not row.get("qc_unavailable")],
            "n_files_discovered": len(entries)}
    state = {**plan, "schema_version": 2, "files": entries, "status": "running", "counts": counts}
    state["retained"] = counts["completed"]
    json_write_atomic(manifest, state)
    for index, row in enumerate(plan["files"], 1):
        source = row["source"]
        entry = entries[source]
        if entry["status"] == "completed":
            continue
        event = {"index": index, "total": len(entries), "file": source, "manifest_json": str(manifest)}
        if progress:
            progress({**event, **counts, "phase": "started"})
        try:
            entry.update(_run_file(tools, row, plan))
        except Exception as exc:  # noqa: BLE001 - record each tool failure before applying batch policy
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        counts["pending"] -= 1
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        json_write_atomic(manifest, state)
        if progress:
            progress({**event, **counts, "phase": entry["status"], "error": entry.get("error")})
        if entry["status"] in ("failed", "requires_review") and not plan["continue_on_error"]:
            break

    state["status"] = "partial_failure" if counts.get("requires_review") or counts["failed"] or counts["pending"] else "completed"
    state["elapsed_ms"] = round((time.monotonic() - started) * 1000)
    summary = {
        key: state[key]
        for key in (
            "job_id",
            "dataset_root",
            "snapshot",
            "status",
            "n_files_discovered",
            "manifest_json",
        )
    }
    metadata = {
        **summary,
        "schema_id": BATCH_SCHEMA,
        "schema_version": "1.0",
        "created_utc": datetime.now(UTC).isoformat(),
        "counts": counts,
        "preprocessing_parameters": plan["preprocessing"],
        "preprocess_version": plan["preprocess_version"],
        "recordings": [
            {
                "input_path": source,
                "status": entry["status"],
                "input_sha256": entry["source_sha256"],
                "output_npz": entry.get("output_npz"),
                "output_metadata_json": entry.get("output_metadata_json"),
                "quality_comparison_json": entry.get("quality_comparison_json"),
                "error": entry.get("error"),
                "qc": entry.get("qc"),
            }
            for source, entry in entries.items()
        ],
    }
    json_write_atomic(batch_meta, metadata)
    json_write_atomic(manifest, state)
    # The resumable manifest changes on a retry. Past results must keep their own
    # counts and per-file outcomes, even after the next successful attempt.
    archive = _output_path(tools, manifest.parent / "history" / uuid4().hex)
    saved = archive / manifest.name
    saved_meta = archive / batch_meta.name
    json_write_atomic(saved, {**state, "manifest_json": str(saved)})
    json_write_atomic(saved_meta, {**metadata, "manifest_json": str(saved)})
    return {
        **summary,
        **counts,
        "requires_review": counts.get("requires_review", 0),
        "batch_metadata_json": str(batch_meta),
        "outcome": batch_outcome(state),
        "n_skipped": len(plan["skipped"]),
        "archived_manifest_json": str(saved),
        "archived_batch_metadata_json": str(saved_meta),
        "first_files": [{**entry, "source": key} for key, entry in list(entries.items())[:10]],
        "note": "Full per-file results and skipped inputs are stored in manifest_json.",
    }


def preprocess_dataset(
    tools,
    *,
    source_dir: str,
    preprocessing: dict,
    recursive: bool = True,
    max_files: int = 1000,
    continue_on_error: bool = True,
    progress=None,
    snapshot: str | None = None,
    retry_failed: bool = False,
) -> dict:
    """Run a checked batch. A retry reuses completed entries and processes failed/pending inputs."""
    plan = preview_batch(
        tools,
        source_dir=source_dir,
        preprocessing=preprocessing,
        recursive=recursive,
        max_files=max_files,
        continue_on_error=continue_on_error,
    )
    if snapshot is not None and snapshot != plan["snapshot"]:
        raise ValueError(_STALE)
    if not plan["files"] and not any(row.get("qc_unavailable") for row in plan["skipped"]):
        raise ValueError("No eligible continuous recordings. Review skipped files and input_sfreq.")
    manifest = Path(plan["manifest_json"])
    metadata = _output_path(tools, manifest.with_name(manifest.stem + "_metadata.json"))
    _output_path(tools, tools.output_root / "processed")
    _output_path(tools, tools.output_root / ".cache" / "operations")
    with operation_lock(manifest.with_suffix(".lock"), timeout=0):
        return _execute(tools, plan, manifest, metadata, retry_failed, progress)
