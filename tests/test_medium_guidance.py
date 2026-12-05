"""Switches, field separation, and platform checks for medium guidance."""
from host_finetune.medium_guidance import MEDIUMS, assemble, profile_fields, validate_output


def test_fields_stay_separate_and_evidence_is_not_prompt_text():
    fields = profile_fields("blog")
    assert fields["perspective"] == ""
    assert fields["evidence"]["n"] == 1419
    text = assemble("blog")
    assert "1419" not in text
    assert "p50" not in text
    assert fields["voice"] in text
    assert fields["format"] in text


def test_switches_drop_parts_without_removing_the_stored_fields():
    assert assemble("x", enabled=False) == ""
    voice_only = assemble("x", format_guidance=False)
    assert profile_fields("x")["voice"] in voice_only
    assert "280" not in voice_only
    format_only = assemble("linkedin", style=False)
    assert format_only.startswith("A complete mid-length post")
    assert profile_fields("linkedin")["voice"] not in format_only


def test_perspective_is_added_only_when_sourced_text_is_passed():
    text = assemble("blog", perspective="Net retention has to be proven before a price increase.")
    assert "Supplied position for this subject:" in text
    assert assemble("blog", perspective="   ") == assemble("blog")


def test_duplicate_sentences_are_not_repeated():
    note = profile_fields("x")["voice"]
    text = assemble("x", perspective=note)
    assert text.count(note) == 1


def test_every_medium_assembles_and_unknown_medium_fails():
    for medium in MEDIUMS:
        assert assemble(medium)
        assert profile_fields(medium)["provenance"].startswith("research_campaign/MEDIUM_PROFILES.json#")
    try:
        assemble("email")
    except ValueError:
        return
    raise AssertionError("email should be rejected")


def test_platform_validators_are_stricter_than_the_prose():
    short = "Founders who still sell should not hire a VP of sales yet."
    assert validate_output("x", short, hit_ceiling=False)["complete"] is True
    assert validate_output("x", short + (" more" * 80), hit_ceiling=False)["over_platform_limit"] is True
    assert validate_output("x", short, hit_ceiling=True)["complete"] is False
    assert validate_output("x", short + " and", hit_ceiling=False)["dangling_ending"] is True
    long = " ".join(["word"] * 90) + "."
    linkedin = validate_output("linkedin", long, hit_ceiling=False)
    assert linkedin["complete"] is True
    assert validate_output("linkedin", "x" * 3001, hit_ceiling=False)["over_platform_limit"] is True
    assert validate_output("blog", " ".join(["word"] * 30) + ".", hit_ceiling=False)["complete"] is False
