"""Write the versioned PersonaRAG shim and record the schema mismatch.

Does not edit persona_pipeline/config/config.py or query lemkin_persona.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from persona_pipeline.config.config import PERSONA_PROFILE_PATH
from persona_pipeline.jobs.persona_rag import rewrite_query


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    source = ROOT / "data/persona_profile.json"
    row = json.loads(source.read_text(encoding="utf-8"))
    mapped = {
        "source": "data/persona_profile.json",
        "source_sha256": file_hash(source),
        "mapping": "favorite_themes.top_content_words_and_bigrams[:8] -> core_topics; vocabulary_tendencies.top_50_content_words -> style.characteristic_words",
        "not_equivalent": "The source file has no core_topics and no style.characteristic_words. The mapped fields are frequent words, not a built persona topic list.",
        "core_topics": row["favorite_themes"]["top_content_words_and_bigrams"][:8],
        "style": {"characteristic_words": row["vocabulary_tendencies"]["top_50_content_words"]},
    }
    destination = EXP / "config/persona_profile_mapped.json"
    destination.write_text(json.dumps(mapped, indent=2), encoding="utf-8")
    empty = {"core_topics": [], "style": {"characteristic_words": []}}
    report = {
        "shipped_path": PERSONA_PROFILE_PATH,
        "shipped_path_exists": Path(PERSONA_PROFILE_PATH).is_file(),
        "mapped_path": "experiments/EXP-20261202-003-model-tournament/config/persona_profile_mapped.json",
        "source_keys": sorted(row.keys()),
        "expected_keys": ["core_topics", "style.characteristic_words"],
        "rewrite_with_mapped_profile": rewrite_query("where AI actually helps a sales team", mapped),
        "rewrite_with_empty_expected_schema": rewrite_query("where AI actually helps a sales team", empty),
        "mechanism": "rewrite_query appends up to four core_topics and fifteen characteristic words. persona_alignment_score is the fraction of those words that appear in a retrieved chunk. The implementation does not run the paper's full agent loop, and this experiment does not query collection lemkin_persona.",
    }
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    (EXP / "metrics/personarag_configuration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"shipped_exists": report["shipped_path_exists"], "rewrite": report["rewrite_with_mapped_profile"][:180]}))


if __name__ == "__main__":
    main()
