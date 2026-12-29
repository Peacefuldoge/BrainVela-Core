"""Exercise human approval with real LangGraph, SQLite, and synthetic EEG."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from eeg_agent import EEGSession
from eeg_agent.batch import preview_batch
from eeg_agent.reproducibility import source_bundle

SINGLE = "preprocess_eeg"
BATCH = "batch_preprocess"


@pytest.fixture(params=["react", "plan-execute", "rewoo"])
def strategy(request):
    pytest.importorskip("langgraph.checkpoint.sqlite", reason="Install the Core langgraph extra")
    return request.param


class LocalModel:
    """Only model replies are scripted. The graph owns approval, execution and status."""

    def __init__(self, tool, args):
        self.tool = tool
        self.args = args

    def plan(self, state, tools, *, rewoo=False, replanning=False):
        args = dict(self.args)
        if replanning:
            # If the graph asks for another attempt, it must get fresh approval.
            if self.tool == BATCH:
                args["preprocessing"] = {**args["preprocessing"], "window_seconds": 1.0}
            else:
                args["window_seconds"] = 1.0
        return [{"id": "E1", "tool": self.tool, "args": args, "depends_on": []}]

    def react(self, messages, tool_schemas):
        from langchain_core.messages import AIMessage, ToolMessage

        if any(isinstance(message, ToolMessage) for message in messages):
            # A conversational answer alone does not prove that the tool succeeded.
            return AIMessage(content="Finished reviewing the tool response.")
        return AIMessage(
            content="", tool_calls=[{"id": "call-1", "name": self.tool, "args": self.args}]
        )

    def summarize(self, state):
        return "Finished reviewing the tool response."


def _recording(path, seed):
    values = np.random.default_rng(seed).normal(0, 6, size=(3, 1500))
    np.savez(path, data=values, sfreq=250.0, channel_names=["F3", "F4", "Cz"], data_unit="uV")


def _digests(directory):
    return {p: sha256(p.read_bytes()).hexdigest() for p in directory.iterdir() if p.is_file()}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _review(tmp_path, strategy, tool, *, with_events=False, replans=0):
    inputs = tmp_path / "data" / "recordings"
    inputs.mkdir(parents=True)
    first = inputs / "first.npz"
    _recording(first, 11)
    settings = {"use_ica": False, "window_seconds": 1.5}
    extras = []
    if with_events:
        events = inputs / "events.tsv"
        events.write_text("onset\tduration\ttrial_type\n0\t6\tEC\n", encoding="utf-8")
        extras.append(events)
        settings.update(events_tsv=str(events), use_cache=False)
    if tool == BATCH:
        _recording(inputs / "second.npz", 22)
        args = {"source_dir": "recordings", "preprocessing": settings}
    else:
        args = {"source": "$input", **settings}
    original = _digests(inputs)
    options = {
        "data_root": inputs.parent,
        "output_root": tmp_path / "out",
        "checkpoint": True,
        "max_replans": replans,
        "llm": LocalModel(tool, args),
    }
    session = EEGSession(**options, strategy=strategy)
    session.set_file(first)
    paused = session.run_agent("Preprocess the selected synthetic recordings.")
    assert paused["status"] == "awaiting_approval"
    (request,) = paused["pending"]
    assert request["tool"] == tool
    if tool == BATCH:
        assert Path(request["arguments"]["source_dir"]) == inputs
        plan = preview_batch(session.tools, source_dir=str(inputs), preprocessing=settings)
        assert {Path(row["source"]) for row in plan["files"]} == set(original)
        proof = plan["snapshot"]
    else:
        assert Path(request["arguments"]["source"]) == first
        proof = source_bundle(first, data_root=inputs.parent, extras=extras)
        assert {Path(row["path"]): row["sha256"] for row in proof} == original
    assert _digests(inputs) == original
    assert not list(session.output_root.rglob("*.npz"))
    # A fresh session must restore the approval from its persisted checkpoint.
    restored = EEGSession(**options, session_id=session.session_id)
    assert restored.get_run(paused["thread_id"])["pending"] == [request]
    return restored, paused["thread_id"], inputs, proof


def _approve(session, thread, inputs, proof, *, after_resume=None):
    before = _digests(inputs)
    version = session.get_run(thread)["updated_at"]
    results = []
    for event in session.resume_run(
        thread, approved=True, input_proof=proof, expected_updated_at=version
    ):
        if event["type"] == "run_resumed" and after_resume:
            # Simulate an external writer between accepting the decision and processing.
            assert _digests(inputs) == before
            after_resume()
            before = _digests(inputs)
        if event["type"] == "run_finished":
            results.append(event)
    (finished,) = results
    assert _digests(inputs) == before
    record = finished["record"]
    saved = session.get_run(thread)
    manifest = _read(saved["manifest"])
    assert saved["status"] == manifest["status"] == finished["status"] == record["status"]
    assert manifest["trace"] == record["trace"]
    return record


def _assert_outputs(session, record, tool, inputs, proof, expected_shape):
    expected = _digests(inputs)
    assert record["status"] == "completed", record["trace"]
    (step,) = (item for item in record["trace"] if item["tool"] == tool)
    assert step["status"] == "ok"
    assert "input_proof" not in step["arguments"]
    result = step["result"]
    if tool == BATCH:
        assert result["completed"] == 2 and not result["failed"]
        manifest = _read(result["manifest_json"])
        assert manifest["snapshot"] == proof
        outputs = {Path(path): row for path, row in manifest["files"].items()}
    else:
        outputs = {inputs / "first.npz": result}
    assert set(outputs) == {p for p in expected if p.suffix == ".npz"}
    for source, row in outputs.items():
        output = Path(row["output_npz"])
        assert output.is_relative_to(session.output_root)
        with np.load(output, allow_pickle=False) as npz:
            assert npz["data"].shape == expected_shape
            assert Path(str(npz["source_file"])) == source
        provenance = _read(row["provenance_json"])
        assert provenance["source_sha256"] == expected[source]
        assert provenance["output_sha256"] == sha256(output.read_bytes()).hexdigest()
        if tool == SINGLE:
            assert provenance["source_bundle"] == proof


@pytest.mark.parametrize(("tool", "with_events"), [(SINGLE, False), (SINGLE, True), (BATCH, False)])
def test_approved_recordings_have_the_reviewed_provenance(tmp_path, strategy, tool, with_events):
    session, thread, inputs, proof = _review(tmp_path, strategy, tool, with_events=with_events)
    record = _approve(session, thread, inputs, proof)
    _assert_outputs(session, record, tool, inputs, proof, (4, 3, 375))


def _change_inputs(inputs, tool, change):
    if change == "add":
        _recording(inputs / "new.npz", 33)
    elif change == "events":
        (inputs / "events.tsv").write_text("onset\tduration\ttrial_type\n0\t6\tEO\n", encoding="utf-8")
    else:
        path = inputs / ("second.npz" if tool == BATCH else "first.npz")
        size = path.stat().st_size
        _recording(path, 44)
        assert path.stat().st_size == size


@pytest.mark.parametrize(
    ("tool", "change"),
    [
        (SINGLE, "replace"),
        (SINGLE, "events"),
        (BATCH, "replace"),
        (BATCH, "add"),
    ],
)
@pytest.mark.parametrize("when", ["before-approval", "after-resume"])
def test_expired_review_cannot_be_reported_as_success(tmp_path, strategy, tool, change, when):
    session, thread, inputs, proof = _review(
        tmp_path,
        strategy,
        tool,
        with_events=change == "events",
        replans=1 if when == "after-resume" else 0,
    )
    reviewed = _digests(inputs)
    if when == "before-approval":
        _change_inputs(inputs, tool, change)
        record = _approve(session, thread, inputs, proof)
    else:
        record = _approve(
            session, thread, inputs, proof, after_resume=lambda: _change_inputs(inputs, tool, change)
        )
    assert _digests(inputs) != reviewed
    assert not list(session.output_root.rglob("*.npz"))
    assert not record["evidence"] and not record["latest_npz"]
    (step,) = (item for item in record["trace"] if item["tool"] == tool)
    assert step["status"] == "error" and step["error"]
    if record["status"] == "awaiting_approval":
        (request,) = record["pending"]
        assert request["tool"] == tool
        assert "input_proof" not in request["arguments"]
    else:
        assert record["status"] == "failed" and record["error"], step["error"]


@pytest.mark.parametrize("tool", [SINGLE, BATCH])
def test_parameter_edit_invalidates_the_previous_approval(tmp_path, strategy, tool):
    session, thread, inputs, proof = _review(tmp_path, strategy, tool)
    reviewed = _digests(inputs)
    old_version = session.get_run(thread)["updated_at"]
    settings = {"window_seconds": 1.0, "use_ica": False}
    edits = {"preprocessing": settings} if tool == BATCH else settings
    list(session.resume_run(thread, parameters=edits, expected_updated_at=old_version))
    current = session.get_run(thread)
    assert current["status"] == "awaiting_approval"
    (pending,) = current["pending"]
    args = pending["arguments"]
    assert (args["preprocessing"] if tool == BATCH else args)["window_seconds"] == 1.0
    with pytest.raises(ValueError):
        list(
            session.resume_run(
                thread, approved=True, input_proof=proof, expected_updated_at=old_version
            )
        )
    assert session.get_run(thread)["pending"] == [pending]
    assert not list(session.output_root.rglob("*.npz"))
    assert _digests(inputs) == reviewed

    if tool == BATCH:
        proof = preview_batch(session.tools, **args)["snapshot"]
    record = _approve(session, thread, inputs, proof)
    _assert_outputs(session, record, tool, inputs, proof, (6, 3, 250))
