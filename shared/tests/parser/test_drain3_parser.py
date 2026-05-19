"""Tests for the Drain3 parser wrapper."""

from __future__ import annotations

from typing import TYPE_CHECKING

from anomaly_shared.parser.drain3_parser import Drain3Parser
from anomaly_shared.parser.vocab import UNK_ID, Vocab

if TYPE_CHECKING:
    from pathlib import Path


def test_identical_inputs_yield_same_template_id(tmp_path: Path) -> None:
    vocab = Vocab()
    parser = Drain3Parser(tmp_path / "drain3.bin", vocab)
    id_a, _ = parser.parse("Connected to DB at 10.0.0.1:5432")
    id_b, _ = parser.parse("Connected to DB at 10.0.0.1:5432")
    assert id_a == id_b


def test_variants_collapse_into_one_template(tmp_path: Path) -> None:
    """Drain3 abstracts <IP> / <NUM>, so similar messages should share a template."""
    vocab = Vocab()
    parser = Drain3Parser(tmp_path / "drain3.bin", vocab)
    # Seed enough variants for Drain3 to converge on a single template.
    ids: set[int] = set()
    for ip in ("10.0.0.1", "10.0.0.2", "10.0.0.3", "192.168.1.5"):
        idx, _ = parser.parse(f"Connected to DB at {ip}:5432")
        ids.add(idx)
    # After convergence we expect 1-2 templates, not 4.
    assert len(ids) <= 2


def test_empty_message_returns_unk(tmp_path: Path) -> None:
    vocab = Vocab()
    parser = Drain3Parser(tmp_path / "drain3.bin", vocab)
    idx, text = parser.parse("")
    assert idx == UNK_ID
    assert text == "<empty>"


def test_whitespace_only_message_returns_unk(tmp_path: Path) -> None:
    vocab = Vocab()
    parser = Drain3Parser(tmp_path / "drain3.bin", vocab)
    idx, text = parser.parse("   \n\t  ")
    assert idx == UNK_ID
    assert text == "<empty>"


def test_very_long_message_truncated_before_mining(tmp_path: Path) -> None:
    vocab = Vocab()
    parser = Drain3Parser(tmp_path / "drain3.bin", vocab)
    long_msg = "log " * 5000  # well over 10k chars
    idx, template = parser.parse(long_msg)
    assert idx != UNK_ID
    assert len(template) <= 10_000


async def test_parse_async_returns_same_result_as_parse(tmp_path: Path) -> None:
    vocab = Vocab()
    parser = Drain3Parser(tmp_path / "drain3.bin", vocab)
    sync_id, sync_text = parser.parse("user 12345 logged in")
    async_id, async_text = await parser.parse_async("user 67890 logged in")
    # Different specific numbers, but should map to the same template after masking.
    assert sync_id == async_id
    assert sync_text == async_text


def test_state_file_persists_across_instances(tmp_path: Path) -> None:
    state_path = tmp_path / "drain3.bin"
    vocab_a = Vocab()
    parser_a = Drain3Parser(state_path, vocab_a)
    for _ in range(5):
        parser_a.parse("payment gateway timeout after 100ms")
    parser_a.save()
    assert state_path.exists()

    # Construct a fresh parser pointed at the same state file.
    vocab_b = Vocab()
    parser_b = Drain3Parser(state_path, vocab_b)
    idx, _ = parser_b.parse("payment gateway timeout after 250ms")
    assert idx != UNK_ID


def test_remine_templates_processes_all(tmp_path: Path) -> None:
    vocab = Vocab()
    parser = Drain3Parser(tmp_path / "drain3.bin", vocab)
    messages = [f"event {i} processed" for i in range(50)]
    count = parser.remine_templates(messages)
    assert count == 50
    assert vocab.template_count >= 1
