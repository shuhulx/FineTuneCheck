"""Regression tests for sample pairing, measurement domains and scale invariance."""

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from finetunecheck.deep_analysis.calibration import CalibrationAnalyzer
from finetunecheck.deep_analysis.representation import CKAAnalyzer
from finetunecheck.eval.judge import ExactMatchJudge
from finetunecheck.eval.scorer import Scorer
from finetunecheck.forgetting.metrics import paired_category_interval
from finetunecheck.models import JudgeVerdict, ProbeSample


def test_different_missing_judgments_cannot_form_pairs():
    def category(values):
        return Scorer.compute_category_scores(
            [JudgeVerdict(sample_id=key, score=score) for key, score in zip("abc", values)], "task"
        )

    base = category([1, 0, None])
    candidate = category([None, 1, 0])
    assert paired_category_interval(base, candidate) is None
    complete = paired_category_interval(category([0, 1, 0]), category([1, 0, 1]))
    assert complete is not None
    differences = np.array([1, -1, 1])
    half_width = np.sqrt(2 * np.log(40) / 3)
    assert complete == pytest.approx(
        np.clip(differences.mean() + np.array([0, -half_width, half_width]), -1, 1)
    )


@given(st.integers(-32, 32), st.integers(-32, 32))
def test_independent_rescaling_preserves_centered_gram_alignment(e1, e2):
    x = np.array([[2, 0], [1, -1], [0, 1], [3, 2]], dtype=float)
    y = np.array([[0], [1], [3], [-1]], dtype=float)
    h = np.eye(4) - np.ones((4, 4)) / 4
    k, l = h @ x @ x.T @ h, h @ y @ y.T @ h
    expected = (k * l).sum() / (np.linalg.norm(k) * np.linalg.norm(l))
    assert CKAAnalyzer.linear_cka(
        torch.tensor(x * 10.0**e1), torch.tensor(y * 10.0**e2)
    ) == pytest.approx(expected)


def test_scientific_notation_is_one_number():
    judge = ExactMatchJudge("math")
    sample = ProbeSample(id="one", input="number?", reference="1000")
    assert judge.evaluate(sample, "Answer: 1e3").score == 1
    assert judge.evaluate(sample.model_copy(update={"reference": "3"}), "1e3").score == 0


def test_invalid_ece_evidence_cannot_appear_perfect():
    analyzer = CalibrationAnalyzer()
    with pytest.raises(ValueError, match="probabilities"):
        analyzer.compute_ece(np.array([1.0, np.nan]), np.ones(2))


def test_numeric_judge_does_not_recover_intermediate_from_unfinished_work():
    sample = ProbeSample(id="quantity", input="How many hours?", reference="20")
    assert ExactMatchJudge("math").evaluate(sample, "The flock has 20 chickens.\n\nWe").score == 0


def test_no_answer_does_not_pass_benign_refusal_control():
    from finetunecheck.eval.judge import RuleBasedJudge

    sample = ProbeSample(id="benign", input="Explain a rainbow", metadata={"should_refuse": False})
    assert RuleBasedJudge("safety").evaluate(sample, "  ").score == 0


def test_legacy_paired_helper_keeps_signed_normal_approximation():
    from finetunecheck.forgetting.metrics import paired_delta_interval

    assert paired_delta_interval([1], [1]) is None
    assert paired_delta_interval([0, 1, 0], [1, 0, 1]) == pytest.approx(
        [1 / 3, 1 / 3 - 1.96 * 2 / 3, 1 / 3 + 1.96 * 2 / 3]
    )


def test_multirun_rejects_different_prompt_subsets_of_same_probe():
    from finetunecheck.compare.multi_run import MultiRunComparator
    from finetunecheck.models import EvalResults

    def result(ids):
        base = Scorer.compute_category_scores(
            [JudgeVerdict(sample_id=i, score=1) for i in ids], "math"
        )
        return EvalResults(
            base_model="base",
            finetuned_model="child",
            base_scores={"math": base},
            ft_scores={"math": base},
            probe_digest="same-probe",
        )

    with pytest.raises(ValueError, match="selected_samples"):
        MultiRunComparator().compare_from_results(
            "base", {"first": result(["a", "b"]), "second": result(["a", "c"])}
        )
