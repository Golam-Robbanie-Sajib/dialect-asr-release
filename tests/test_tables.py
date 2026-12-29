"""The tables printed from results/ must show the numbers of the paper."""

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "paper" / "make_tables.py"


def table(name):
    return subprocess.run(
        [sys.executable, SCRIPT, name], check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def test_every_table_prints():
    text = subprocess.run([sys.executable, SCRIPT], check=True, capture_output=True, text=True, encoding="utf-8").stdout
    assert all(f"Table {n}." in text for n in range(3, 11))


def test_headline_numbers():
    text = table("10")
    assert "36.90 / 72.62" in text  # 1B system, greedy
    assert "35.03" in text  # 1B system with language models
