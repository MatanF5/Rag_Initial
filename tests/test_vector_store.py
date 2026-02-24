"""
Unit tests for vector_store: source filtering.
Run: pytest tests/ -v
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from vector_store import EXCLUDED_SOURCES


def test_excluded_sources_defined():
    assert "poisoned_sample.md" in EXCLUDED_SOURCES
