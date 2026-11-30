#!/usr/bin/env python3
"""Verify and admit reviewed sources for candidate claim extraction only.

Creates a new immutable experiment artifact; previous catalogs and claims stay
unchanged. Source admission never constitutes claim approval.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "experiments/EXP-20261124-002-ontology-automation/sources.json"
CHROME_MARKERS = (
    "Your email address will not be published", "Comment *", "Related Posts",
    "Subscribe Now", "Select Page", "SaaStr AI ·",
)

# Web checks compare current SaaStr pages to the immutable historical corpus.
# A byline was also explicitly confirmed by Andrea for every listed source.
PAGE_CHECKS: dict[str, dict] = {
    "002": {"fetch": "direct_page", "body_version": "material_live_page_drift", "notes": [
        "Live page title says B2B rather than frozen SaaS; live lead says 30–60 days while frozen 2024 corpus says 90 days. Keep the frozen number historical-only; do not silently refresh or mix versions."
    ]},
    "003": {"fetch": "direct_page", "body_version": "main_text_matches_frozen", "notes": []},
    "004": {"fetch": "direct_page", "body_version": "main_text_matches_frozen", "notes": [
        "B2B/B2C statements are quoted examples; do not turn either hypothetical into a general market statistic."
    ]},
    "005": {"fetch": "direct_page", "body_version": "main_text_matches_frozen", "notes": [
        "Mailchimp and founder ownership figures are historical examples; preserve company and time context."
    ]},
    "006": {"fetch": "direct_page", "body_version": "main_text_matches_frozen", "notes": []},
    "007": {"fetch": "direct_page", "body_version": "main_text_matches_frozen", "notes": [
        "The 97% figure is explicitly a SaaStr survey response; do not state it as an independently verified universal rate."
    ]},
    "008": {"fetch": "direct_page", "body_version": "main_text_matches_with_title_edit", "notes": [
        "Live title says B2B rather than frozen SaaS; body is materially the same. Exclude the ‘More here’ cross-link and linked headline from claim evidence."
    ]},
    "009": {"fetch": "direct_page", "body_version": "main_text_matches_frozen", "notes": []},
    "010": {"fetch": "direct_page", "body_version": "material_live_page_expansion", "notes": [
        "The current page has substantial newer 2026 material absent from the frozen 2025 text. Extract only from frozen text; never import live additions. Michelle Benfer is mentioned as a resource, not as the source of Jason’s advice."
    ]},
    "011": {"fetch": "search_result_after_http_429", "body_version": "frozen_article_identity_confirmed", "notes": [
        "Direct fetch was rate-limited; indexed article confirms Jason Lemkin byline and article identity. Preserve RevenueCat figures with their app/subscription denominator and scope."
    ]},
    "012": {"fetch": "direct_page", "body_version": "main_text_matches_frozen", "notes": [
        "Peter Gassner is the speaker for the referenced quarter-by-quarter experience; do not attribute his statement to Jason. Exclude ‘More here’ link text."
    ]},
    "015": {"fetch": "direct_page", "body_version": "main_text_matches_frozen", "notes": [
        "HubSpot/Salesforce percentages refer to SaaStr Annual attendees and a SaaStr survey, not all startups. Preserve sample/time qualifications; exclude cross-link text."
    ]},
    "016": {"fetch": "direct_page", "body_version": "main_text_matches_frozen", "notes": [
        "CRO compensation and advisor-hours calculation is a hypothetical worked example, not a market-wide salary benchmark. Exclude related-post link."
    ]},
    "017": {"fetch": "search_result_after_http_429", "body_version": "frozen_article_identity_confirmed", "notes": [
        "Direct fetch was rate-limited; indexed article confirms Jason Lemkin byline and matching body. Its definition quotation is a Jason post; preserve the attribution/date and exclude the related-post link."
    ]},
    "018": {"fetch": "direct_page", "body_version": "main_text_matches_frozen", "notes": [
        "Embedded social post is signed by Jason; preserve its date. Exclude image credit and ‘here’ cross-link text."
    ]},
    "019": {"fetch": "direct_page", "body_version": "main_text_matches_frozen_with_embedded_third_party", "notes": [
        "Exclude the embedded ‘Don’t Just Hire Mr. Nice…’ quote and Feb. 12, 2024 tweet from Jason-claim extraction; it is authored by @saastr. Exclude image-credit line."
    ]},
    "021": {"fetch": "search_result_after_http_429", "body_version": "frozen_article_identity_confirmed", "notes": [
        "Direct fetch was rate-limited; indexed article confirms Jason Lemkin byline. Preserve each company, metric, and historical period (Twilio, Veeva, Palantir, Nvidia); do not present old figures as current. The embedded Jason post is explicitly signed."
    ]},
    "022": {"fetch": "direct_page", "body_version": "main_text_matches_frozen", "notes": [
        "PagerDuty, Slack, and Box are comparison examples; keep each company bound to its own metric and do not treat those figures as reader-company data. Exclude related-link text."
    ]},
    "023": {"fetch": "search_result_after_http_429", "body_version": "frozen_article_identity_confirmed", "notes": [
        "Direct fetch was rate-limited; indexed article confirms Jason Lemkin byline and matching text. The 40% revenue and ~10% retention figures describe SaaStr’s own sponsor observations, not a general causal result."
    ]},
}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chroma-db", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}")
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    prior_admissions = {row["source_id"]: json.dumps(row, sort_keys=True) for row in catalog if row["author_status"] == "human_admitted"}
    if len(prior_admissions) != 5:
        raise ValueError("Expected exactly five previously-admitted sources")
    candidates = [row for row in catalog if row.get("development_question_id", "").startswith("dev_candidate_")]
    pending = [row for row in candidates if row.get("author_status") != "human_admitted"]
    pending.sort(key=lambda row: int(row["development_question_id"].rsplit("_", 1)[1]))
    expected = {"002", "003", "004", "005", "006", "007", "008", "009", "010", "011", "012", "015", "016", "017", "018", "019", "021", "022", "023"}
    numbers = {row["development_question_id"].rsplit("_", 1)[1] for row in pending}
    if numbers != expected or len(pending) != 19 or len(candidates) != 24 or len(catalog) != 24:
        raise ValueError(f"Source set mismatch: pending={sorted(numbers)}, total={len(catalog)}")
    if set(PAGE_CHECKS) != expected:
        raise ValueError("Page verification notes do not cover exactly the 19 approved sources")

    db_path = args.chroma_db.expanduser().resolve()
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    checks = []
    try:
        for row in pending:
            source_number = row["development_question_id"].rsplit("_", 1)[1]
            body_hash = sha256(row["body"])
            if body_hash != row["body_sha256"]:
                raise ValueError(f"Frozen body SHA-256 mismatch: source {source_number}")
            if row["split"] != "train" or len(row.get("chroma_ids", [])) != 1:
                raise ValueError(f"Invalid train-index mapping: source {source_number}")
            metadata_rows = connection.execute(
                "SELECT m.key,m.string_value,m.int_value FROM embeddings e "
                "JOIN embedding_metadata m ON m.id=e.id WHERE e.embedding_id=?",
                [row["chroma_ids"][0]],
            ).fetchall()
            metadata = {key: text if text is not None else number_value for key, text, number_value in metadata_rows}
            if metadata.get("split") != "train" or metadata.get("group_id") != row["group_id"]:
                raise ValueError(f"Chroma split/group mismatch: source {source_number}")
            if metadata.get("chroma:document") != row["body"]:
                raise ValueError(f"Frozen body is not exact mapped Chroma text: source {source_number}")
            contamination = [marker for marker in CHROME_MARKERS if marker.casefold() in row["body"].casefold()]
            if contamination:
                raise ValueError(f"Navigation/ad/comment contamination found: source {source_number}: {contamination}")
            page = PAGE_CHECKS[source_number]
            row["author_status"] = "human_admitted"
            row["source_caveat"] = "; ".join(page["notes"]) if page["notes"] else "Frozen text verified against exact mapped train-only Chroma document; extraction only."
            row["source_admission"] = {
                "decision": "admit_for_candidate_claim_extraction_only",
                "reviewer": "Andrea",
                "reviewed_at": "2026-11-27",
                "authorship_basis": "Andrea confirmed Jason Lemkin as listed author on the original SaaStr page.",
                "original_url": row["url"],
                "original_page_check": page["fetch"],
                "content_version_check": page["body_version"],
                "frozen_body_sha256": body_hash,
                "mapped_chroma_id": row["chroma_ids"][0],
                "frozen_text_exactly_matches_chroma_document": True,
                "train_split_and_group_match": True,
                "chrome_marker_scan": "passed",
                "claim_approval": "not_granted",
            }
            row["candidate_extraction_notes"] = [
                "Immutable frozen text is the extraction authority; do not mix newer page text into it.",
                "A byline applies to article narration only. Preserve quoted speakers, survey sample frames, hypothetical status, numbers, time, and conditions.",
                "Ignore unrelated navigation, ads, comment forms, image credits, and related-post link labels.",
                *page["notes"],
            ]
            checks.append({
                "source_number": source_number, "source_id": row["source_id"], "title": row["title"], "url": row["url"],
                "listed_author_review": "Andrea-approved Jason Lemkin byline", "live_page_fetch": page["fetch"],
                "live_page_comparison": page["body_version"], "frozen_sha256": body_hash,
                "chroma_id": row["chroma_ids"][0], "exact_chroma_text_match": True,
                "train_split_group_match": True, "chrome_scan": "passed",
                "candidate_extraction_only": True, "claim_human_approval": False, "notes": page["notes"],
            })
    finally:
        connection.close()

    # Confirm the five existing admission records have not changed.
    after_admissions = {row["source_id"]: json.dumps(row, sort_keys=True) for row in catalog if row["source_id"] in prior_admissions}
    if after_admissions != prior_admissions:
        raise ValueError("One of the five existing source admissions changed")

    out.mkdir(parents=True)
    (out / "sources.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "experiment_id": out.name, "verified_at": datetime.now(timezone.utc).isoformat(), "reviewer": "Andrea",
        "result": "19 sources admitted for candidate claim extraction only", "source_count": len(catalog),
        "previously_admitted_preserved": 5, "newly_admitted": len(checks),
        "frozen_hash_matches": len(checks), "exact_chroma_text_matches": len(checks),
        "train_split_group_matches": len(checks), "chrome_contamination_found": 0, "claim_approvals_granted": 0,
        "limitations": [
            "A listed byline is source-level authorship evidence, not proof that every quote, survey result, hypothetical, or referenced person's view is Jason Lemkin's.",
            "The frozen historical text is the source for extraction; live-page edits are not silently incorporated.",
            "Direct fetches for 011, 017, 021, and 023 were rate-limited; indexed page results confirmed the author/article, while exact frozen-to-Chroma integrity was checked locally.",
            "Source approval does not approve extracted claims, mark them human-approved, or publish them to the evidence library.",
        ],
        "sources": checks,
    }
    (out / "source-admission-verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "experiment_id": out.name, "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "Source-level authorship/text-integrity gate; source use admitted for candidate extraction only.",
        "reviewer": "Andrea", "inputs": {
            "source_catalog": str(CATALOG.relative_to(ROOT)),
            "source_catalog_sha256": hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
            "chroma_db": str(db_path), "chroma_db_sha256": hashlib.sha256(db_path.read_bytes()).hexdigest(),
            "approved_source_numbers": sorted(expected, key=int), "review_date": "2026-11-27",
        },
        "outputs": {"sources": "sources.json", "verification_report": "source-admission-verification.json"},
        "policy": {"admission_scope": "candidate_claim_extraction_only", "claims_human_approved": False, "five_prior_admissions_preserved": True},
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "newly_admitted": len(checks), "previously_admitted_preserved": 5,
                      "hash_matches": len(checks), "exact_chroma_matches": len(checks), "chrome_contamination": 0,
                      "claim_approvals": 0}, indent=2))


if __name__ == "__main__":
    main()
