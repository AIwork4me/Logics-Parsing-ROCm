"""Round-2 authority tests for Logics-Parsing-ROCm (no GPU).

Validates the model card's round-2 fields against the central engine and checks
the contract lock. This is a real, collected test suite (not N/A) — it does not
import the inference runtime.
"""

from __future__ import annotations
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CARD = REPO / "model_card_v2.json"
LOCK = REPO / ".rocmdoc" / "spec-lock.json"

pytest.importorskip("omnidocbench_rocm")
from omnidocbench_rocm import model_card_v2 as mc  # noqa: E402

try:  # run_spec is a Round-2 central module; the published engine may predate it
    from omnidocbench_rocm import run_spec as rs  # noqa: E402
except ImportError:
    rs = None


def test_card_v2_valid():
    card = json.loads(CARD.read_text())
    problems = mc.validate_card_v2(card)
    assert problems == [], problems


def test_results_have_round2_identity():
    card = json.loads(CARD.read_text())
    for res in card["results"]:
        assert res.get("producer_assurance") in ("submitted", "evidence-complete"), res.get(
            "result_id"
        )
        assert res.get("run_spec") and res.get("run_spec_hash"), res.get("result_id")
        assert res.get("comparison_track_id"), res.get("result_id")


def test_run_spec_hash_recomputes():
    if rs is None:
        pytest.skip("run_spec (Round-2 central) not in the installed engine")
    card = json.loads(CARD.read_text())
    for res in card["results"]:
        spec = res["run_spec"]
        assert rs.run_spec_hash(spec) == res["run_spec_hash"], res.get("result_id")


def test_license_split_present():
    card = json.loads(CARD.read_text())
    lic = card.get("licenses", {})
    assert "code" in lic and "model" in lic
    assert lic["model"].get("category") in (
        "open-source-ai",
        "open-weights",
        "source-available",
        "restricted",
        "closed",
        "unknown",
    )


def test_spec_lock_pins_central_contract():
    lock = json.loads(LOCK.read_text())
    assert lock.get("central_commit") and len(lock["central_commit"]) == 40
    cohort = lock.get("cohort", {})
    assert cohort.get("contract_release", "").startswith("rocmdoc-contracts-")
    assert cohort.get("conformance_release", "").startswith("rocmdoc-conformance-")
