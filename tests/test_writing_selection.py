"""Checks for the writing-selection topic filter and figure gate."""
from __future__ import annotations

import importlib.util
from pathlib import Path


def load_rules():
    path = Path(__file__).resolve().parents[1] / "experiments/EXP-20261201-007-writing-selection/config/rules.py"
    spec = importlib.util.spec_from_file_location("writing_selection_rules", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ordinary_topic_words_stay():
    rules = load_rules()
    post = "Customer retention is the whole game once the first logos are in."
    kept, label = rules.keep_topic("customer retention", post, "x")
    assert kept
    assert label == "ordinary_phrase_overlap"


def test_long_verbatim_topic_is_rejected():
    rules = load_rules()
    topic = "founders should hire the salesperson before the product is finished"
    post = "My view: founders should hire the salesperson before the product is finished, then coach them."
    kept, label = rules.keep_topic(topic, post, "x")
    assert not kept
    assert label == "distinctive_phrase"


def test_june_abbreviation_matches():
    rules = load_rules()
    assert rules.date_covered("June 2024", "The round closed in June '24.")
    assert rules.date_covered("June 2024", "Closed June 2024 with the same lead.")
    assert not rules.date_covered("June 2024", "The round closed in June 2023.")


def test_extra_price_is_invented():
    rules = load_rules()
    instruction = "Pewter Foundry has $9.4 million ARR and 28 customers."
    answer = "Pewter Foundry is at $9.4M ARR. It also charges $99 a month and grew 34%."
    invented = rules.invented_figures(instruction, answer)
    assert "$9.4m" not in invented
    assert "$99" in invented
    assert "34%" in invented
