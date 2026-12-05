"""Calibration cases for completion-assessment.v1."""
from host_finetune.completion_assessment import EVALUATOR_VERSION, assess


def _long(ending: str) -> str:
    body = " ".join(
        ["The founder still has to know the product before a new executive can help."] * 12
    )
    return body + "\n" + ending


NOTE = _long("(note: an updated SaaStr Classic post)")
QUOTE = _long("There is a Steve Jobs line for this:\n“Real artists ship.”")
EMBED = _long("Price the renewal before the champion leaves. Do it accordingly.\npic.twitter.com/6zZS9XyG6P")


def test_version_is_explicit():
    assert EVALUATOR_VERSION == "completion-assessment.v2"


def test_parenthetical_author_note_is_finished():
    row = assess("blog", NOTE, stop_reason="corpus")
    assert row["closing_class"] == "parenthetical_note"
    assert row["legitimate_author_closing"] is True
    assert row["finished"] is True
    assert row["substantive_complete"] is True


def test_closed_quotation_does_not_need_a_period_after_the_quote():
    row = assess("blog", QUOTE, stop_reason="eos")
    assert row["closing_class"] == "closed_quote"
    assert row["finished"] is True


def test_embed_after_a_finished_sentence_is_an_artifact_not_a_fragment():
    row = assess("blog", EMBED, stop_reason="eos")
    assert row["formatting_artifact"] is True
    assert row["finished"] is True


def test_eos_is_not_enough_when_the_sentence_is_cut():
    cut = " ".join(NOTE.split()[:40]) + " and"
    row = assess("blog", cut, stop_reason="eos")
    assert row["natural_eos"] is True
    assert row["finished"] is False
    assert row["closing_class"] == "dangling"


def test_a_deliberate_mid_article_cut_is_not_finished():
    words = NOTE.split()
    cut = " ".join(words[: max(8, len(words) // 3)])
    row = assess("blog", cut, stop_reason="corpus")
    assert row["finished"] is False


def test_colon_lead_in_is_not_a_finished_article():
    text = NOTE + "\nThe video from SaaStr Annual is here:"
    row = assess("blog", text, stop_reason="eos")
    assert row["closing_class"] == "colon_lead_in"
    assert row["finished"] is False


def test_ceiling_is_not_finished_even_with_a_period():
    text = " ".join(["word"] * 100) + "."
    row = assess("blog", text, stop_reason="ceiling", hit_ceiling=True)
    assert row["finished"] is False
    assert row["reason"] == "token_ceiling"


def test_x_does_not_require_terminal_punctuation():
    post = "Founders who still sell should not hire a VP of sales yet"
    scored = assess("x", post, stop_reason="eos")
    assert scored["finished"] is True
    assert scored["characters"] <= 280


def test_x_fragment_and_overlong_post_both_fail():
    short = assess("x", "Sales is hard.", stop_reason="eos")
    assert short["finished"] is False
    post = "Founders who still sell should not hire a VP of sales yet."
    assert assess("x", post, stop_reason="eos")["finished"] is True
    assert assess("x", post + (" more" * 80), stop_reason="eos")["reason"] == "over_platform_limit"
