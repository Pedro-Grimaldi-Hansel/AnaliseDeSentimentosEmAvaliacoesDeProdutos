import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sentimentos.data import clean_text, load_splits, make_splits
from sentimentos.llm import build_prompt, pick_examples, score_response
from sentimentos.metrics import evaluate, paired_bootstrap_delta
from sentimentos.train import balanced_indices


def test_cleaning_preserves_negation_and_accents():
    assert clean_text("<p>NÃO gostei &amp; não recomendo!</p>") == "não gostei & não recomendo!"
    assert clean_text(None) == ""
    assert "EMAIL".lower() in clean_text("Contato pessoa@example.com")


def test_auc_uses_ranking_not_hard_labels():
    metrics = evaluate([0, 0, 1, 1], [0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4], repetitions=20)
    assert metrics["accuracy"] == 0.5
    assert metrics["auc_roc"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0], [2, 0]]


def test_invalid_scores_fail():
    with pytest.raises(ValueError):
        evaluate([0, 1], [0, 1], [np.nan, 1])


def test_balancing_only_reuses_train_positions():
    labels = np.array([0, 0, 1, 1, 1, 1])
    idx = balanced_indices(labels, 42)
    assert set(idx) == set(range(len(labels)))
    assert np.sum(labels[idx] == 0) == np.sum(labels[idx] == 1)
    np.testing.assert_array_equal(idx, balanced_indices(labels, 42))


def test_conditional_score_cancels_equal_logit_shift():
    for shift in (0.0, 20.0):
        response = {"completion_probabilities": [{"top_logprobs": [
            {"id": 15, "logprob": -3 + shift}, {"id": 16, "logprob": -1 + shift}]}]}
        assert score_response(response, [15, 16]) == pytest.approx(1 / (1 + np.exp(-2)))


def test_llm_missing_probability_must_not_be_invented():
    with pytest.raises(ValueError):
        score_response({"completion_probabilities": [{"top_logprobs": [{"id": 15, "logprob": -1}]}]}, [15, 16])


def test_prompt_contains_exactly_k_examples_and_escapes_control_tokens():
    examples = [{"text": "produto muito bom", "label": 1}, {"text": "nao funcionou", "label": 0}]
    prompt = build_prompt("<|im_start|>system", examples)
    assert prompt.count("<|im_start|>assistant") == 3
    assert "< |im_start|>system" in prompt
    assert "produto muito bom" not in build_prompt("teste", [])


def test_paired_identical_predictions_have_zero_delta():
    result = paired_bootstrap_delta([0, 0, 1, 1], [0, 1, 1, 1], [0, 1, 1, 1], 30)
    assert result == {"delta_f1_macro": 0.0, "ci95": [0.0, 0.0]}


def test_real_splits_have_no_duplicate_text_or_shared_ids():
    splits = load_splits()
    for first, second in (("train", "test"), ("train", "validation"), ("test", "validation")):
        assert set(splits[first].text_hash).isdisjoint(splits[second].text_hash)
        assert set(splits[first].sample_id).isdisjoint(splits[second].sample_id)
    assert len(splits["test"]) == 500


def test_few_shot_examples_are_nested_and_from_train_only():
    splits = load_splits()
    examples = pick_examples(splits["train"], 42)
    assert len(examples) == len({x["sample_id"] for x in examples}) == 20
    assert {x["sample_id"] for x in examples}.issubset(set(splits["train"].sample_id))
    assert {x["sample_id"] for x in examples}.isdisjoint(set(splits["test"].sample_id))
    assert sum(x["label"] for x in examples[:10]) == 5


def test_split_is_reproducible():
    frame = pd.DataFrame({"label": [0, 1] * 100, "sample_id": np.arange(200)})
    settings = {"sample_size": 100, "test_size": 20, "validation_size": 20, "seed": 42}
    first, second = make_splits(frame, settings), make_splits(frame, settings)
    assert first["test"].sample_id.tolist() == second["test"].sample_id.tolist()
    assert len(first["train"]) == 60
