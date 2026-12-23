"""Tests for the evaluation framework (evaluator & benchmark runner)."""

from __future__ import annotations

import asyncio
import csv
from pathlib import Path

import pytest

from src.eval.benchmark import load_topics, run_benchmark
from src.eval.evaluator import DimensionScore, EvaluationResult, OfflineDemoEvaluator


class TestEvaluatorModels:
    """Tests for DimensionScore and EvaluationResult."""

    def test_overall_score_averages_four_dimensions(self):
        res = EvaluationResult(
            topic="Test topic",
            factual_accuracy=DimensionScore(4, "Solid"),
            comprehensiveness=DimensionScore(5, "Complete"),
            coherence=DimensionScore(4, "Clear"),
            citation_quality=DimensionScore(3, "Adequate"),
        )
        assert res.overall_score == 4.0
        as_dict = res.to_dict()
        assert as_dict["topic"] == "Test topic"
        assert as_dict["overall_score"] == 4.0

    def test_dimension_score_rejects_out_of_range(self):
        with pytest.raises(ValueError):
            DimensionScore(0, "Too low")
        with pytest.raises(ValueError):
            DimensionScore(6, "Too high")


class TestBenchmarkHelpers:
    """Tests for topic loading and offline demo benchmarking."""

    def test_load_topics_filters_complexity_and_ignores_invalid_indices(self):
        all_topics = load_topics()
        assert len(all_topics) > 0

        hard_topics = load_topics(complexity="hard")
        assert all(t["complexity"] == "hard" for t in hard_topics)

        # Negative and out-of-range indices must be ignored safely
        subset = load_topics(indices=[-1, 0, 9999])
        assert len(subset) == 1
        assert subset[0] == all_topics[0]

    def test_offline_demo_evaluator_scores_report(self):
        evaluator = OfflineDemoEvaluator()
        report = (
            "# Topic\n\n## Summary\n\n"
            + ("Verified analysis word " * 30)
            + "https://example.org\n\n## Sources\n\n1. [Ref](https://example.org)\n"
        )
        result = asyncio.run(evaluator.evaluate("Topic", report))
        assert 1.0 <= result.overall_score <= 5.0
        assert result.citation_quality.score == 4

    def test_run_benchmark_demo_writes_csv(self, tmp_path: Path):
        topics = load_topics(indices=[0, 1])
        out_csv = tmp_path / "bench.csv"

        results = asyncio.run(run_benchmark(topics, output_path=out_csv, demo=True))
        assert len(results) == 2
        assert out_csv.is_file()

        with open(out_csv, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert len(rows) == 3  # header + 2 results
        assert rows[0][0] == "Topic"
