"""GSM8K answers with the same value compare equal however the decimals are written."""

import pytest

from evaluations.eval_datasets.gsm8k import extract_ground_truth, extract_predicted_answer


@pytest.mark.parametrize(
    "response, reference",
    [
        ('{"answer": "18"}', "9 * 2 = 18\n#### 18"),
        ('{"answer": "$18.00"}', "9 * 2 = 18\n#### 18"),
        ("She makes $1,600.00 in total.\n#### 1600.0", "#### 1,600"),
        ("The answer is 12.50", "#### 12.5"),
        ("The answer is -3.0", "#### -3"),
        ("The answer is 0.0", "#### 0"),
        ("The answer is 100", "#### 100"),
    ],
)
def test_equal_values_match(response, reference):
    assert extract_predicted_answer(response) == extract_ground_truth(reference)


@pytest.mark.parametrize("response", ["The answer is 18.05", "The answer is 180", "The answer is 1.8"])
def test_different_values_do_not_match(response):
    assert extract_predicted_answer(response) != extract_ground_truth("#### 18")
