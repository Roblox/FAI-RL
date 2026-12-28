"""MMLU answers are read from whole choice letters, not the first letter of a word."""

import pytest

from evaluations.eval_datasets.mmlu import extract_predicted_answer


@pytest.mark.parametrize(
    "response, expected",
    [
        ('{"answer": "B"}', "B"),
        ("B", "B"),
        ("B. Paris", "B"),
        ("The answer is B.", "B"),
        ("Answer: B", "B"),
        ("Option B is the best answer", "B"),
        ("The answer is option B", "B"),
        ("The answer should be B", "B"),
        ("Option B is correct", "B"),
        # Used to be read as C, from "choice".
        ("The answer is choice B", "B"),
    ],
)
def test_reads_the_stated_choice(response, expected):
    assert extract_predicted_answer(response) == expected


@pytest.mark.parametrize(
    "response",
    [
        "",
        "   ",
        "The answer is clearly the second one",
        "The answer should be determined by the court",
        "Because light travels faster than sound",
        "Given the options, none of them fit",
    ],
)
def test_does_not_read_a_choice_from_the_start_of_a_word(response):
    assert extract_predicted_answer(response) is None
