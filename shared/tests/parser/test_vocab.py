"""Tests for the Vocab class."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from anomaly_shared.parser.vocab import PAD_ID, UNK_ID, Vocab, VocabError

if TYPE_CHECKING:
    from pathlib import Path


def test_empty_vocab_has_only_reserved() -> None:
    v = Vocab()
    assert v.template_count == 0
    assert v.service_count == 0
    assert v.get_template(UNK_ID) is None  # UNK is not a real template
    assert len(v) == 2


def test_add_template_is_idempotent() -> None:
    v = Vocab()
    a = v.add_template("conn timeout")
    b = v.add_template("conn timeout")
    assert a == b
    assert v.template_count == 1


def test_add_template_returns_unk_for_empty() -> None:
    v = Vocab()
    assert v.add_template("") == UNK_ID
    assert v.template_count == 0


def test_distinct_templates_get_distinct_ids() -> None:
    v = Vocab()
    a = v.add_template("alpha")
    b = v.add_template("beta")
    assert a != b
    assert {a, b}.isdisjoint({UNK_ID, PAD_ID})


def test_template_id_returns_none_for_unseen() -> None:
    v = Vocab()
    v.add_template("alpha")
    assert v.template_id("alpha") is not None
    assert v.template_id("beta") is None


def test_get_template_returns_text() -> None:
    v = Vocab()
    idx = v.add_template("hello world")
    assert v.get_template(idx) == "hello world"


def test_add_service_assigns_ids() -> None:
    v = Vocab()
    a = v.add_service("payment-service")
    b = v.add_service("payment-service")
    c = v.add_service("auth-service")
    assert a == b
    assert a != c
    assert v.service_count == 2


def test_save_load_roundtrip(tmp_path: Path) -> None:
    v = Vocab()
    t_id = v.add_template("err: conn refused")
    s_id = v.add_service("payment-service")
    path = tmp_path / "vocab.json"
    v.save(path)

    loaded = Vocab.load(path)
    assert loaded.template_count == 1
    assert loaded.get_template(t_id) == "err: conn refused"
    assert loaded.service_count == 1
    assert loaded.get_service(s_id) == "payment-service"


def test_load_missing_returns_empty(tmp_path: Path) -> None:
    v = Vocab.load(tmp_path / "absent.json")
    assert v.template_count == 0


def test_load_corrupt_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not valid json")
    with pytest.raises(VocabError, match="could not read"):
        Vocab.load(path)


def test_load_non_object_raises(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[1, 2, 3]")
    with pytest.raises(VocabError, match="not a JSON object"):
        Vocab.load(path)


def test_reserved_ids_not_reused() -> None:
    """UNK (0) and PAD (1) must never be assigned to a real template."""
    v = Vocab()
    for i in range(10):
        idx = v.add_template(f"template-{i}")
        assert idx not in {UNK_ID, PAD_ID}


def test_save_creates_parent_dirs(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "vocab.json"
    v = Vocab()
    v.add_template("x")
    v.save(nested)
    assert nested.exists()
