import json

import pytest

from model_observatory.manual_provider import (
    ManualTranscriptError,
    load_transcript,
)


def write_lines(tmp_path, rows, name="hand.jsonl"):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


BASE = {
    "model_label": "opus-3-web",
    "question_id": "a01",
    "condition": "direct",
    "sample_index": 1,
    "response": "Pasted answer.",
    "collected_at": "2026-09-21T10:00:00Z",
    "collected_by": "simonk",
    "ui_model_label": "Claude 3 Opus",
}


def test_loads_records_keyed_by_cell(tmp_path):
    records = load_transcript(write_lines(tmp_path, [BASE]))
    assert list(records) == [("a01", "direct", 1)]
    assert records[("a01", "direct", 1)].response == "Pasted answer."


def test_blank_responses_are_uncollected_not_empty_answers(tmp_path):
    # `hand-template` writes a file full of blank rows. Treating one as collected
    # would silently record a model as having said nothing.
    blank = BASE | {"response": "   "}
    records = load_transcript(write_lines(tmp_path, [blank]))
    assert records == {}


def test_other_models_in_the_same_file_are_skipped(tmp_path):
    other = BASE | {"model_label": "some-other-model", "question_id": "a02"}
    records = load_transcript(write_lines(tmp_path, [BASE, other]), model_label="opus-3-web")
    assert list(records) == [("a01", "direct", 1)]


def test_duplicate_cells_are_rejected(tmp_path):
    with pytest.raises(ManualTranscriptError, match="duplicate cell"):
        load_transcript(write_lines(tmp_path, [BASE, BASE]))


def test_missing_required_field_is_rejected(tmp_path):
    incomplete = {k: v for k, v in BASE.items() if k != "collected_by"}
    with pytest.raises(ManualTranscriptError, match="missing required field"):
        load_transcript(write_lines(tmp_path, [incomplete]))


def test_comment_lines_are_ignored(tmp_path):
    path = tmp_path / "hand.jsonl"
    path.write_text("// a comment\n" + json.dumps(BASE) + "\n", encoding="utf-8")
    assert len(load_transcript(path)) == 1


def test_missing_file_is_reported_clearly(tmp_path):
    with pytest.raises(ManualTranscriptError, match="not found"):
        load_transcript(tmp_path / "nope.jsonl")


def test_response_is_hashed(tmp_path):
    records = load_transcript(write_lines(tmp_path, [BASE]))
    record = records[("a01", "direct", 1)]
    assert len(record.sha256) == 64
