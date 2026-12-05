import json
from pathlib import Path

rows = [
    ("M-PANZA", "Panza", 7, "none", "Obtain the PDF."),
    ("M-LONGFORM", "LongForm instruction reconstruction", 7, "EXP-20261120-002 is a title restatement, not this paper", "Obtain the PDF. Do not train another title paraphrase."),
    ("M-STYLEADAPTED", "StyleAdaptedLM base-then-instruct merge", 5, "EXP-20261116-001 and EXP-20261116-002", "Do not repeat the confounded merge."),
    ("M-TINYSTYLER", "TinyStyler meaning-preserving rewrite", 7, "EXP-20261117-003 rewrites were rejected", "Obtain the 800M model and a meaning-preserving set."),
    ("M-EDITORS", "EDITORS content/style subspaces", 7, "none", "Obtain the PDF."),
    ("M-CHARACTERBOT", "CharacterBot essay tasks", 2, "none", "Read section 4 of local [005]."),
    ("M-CHARLORA", "CharLoRA shared plus task adapters", 2, "none", "Copy the update rule. Do not use one LoRA."),
    ("M-APR", "Authorial perspective reframing", 2, "none", "Build a checked third-person paraphrase set only after attribution review."),
    ("M-AUTHORMIX", "AuthorMix multi-author adapters", 7, "none", "Obtain the PDF and a lawful second author."),
    ("M-STYLEVECTOR", "StyleVector contrastive activation", 5, "EXP-20261120-003", "Audit the screen against the method section before another run."),
    ("M-KONEN", "Konen exemplar activation vectors", 2, "none", "Extract the layer formula."),
    ("M-GLASS", "GLASS", 7, "none", "Obtain the PDF. A hidden-state vector is not this method."),
    ("M-DSPA", "DSPA", 7, "none", "Obtain the PDF."),
    ("M-PPLUG", "Persona-Plug user embedder", 2, "none", "Implement their embedder. Retrieved passages are not it."),
    ("M-RAGS-STYLE", "RAGs to Style Wegmann retrieval", 7, "none", "Obtain the Wegmann 2022 checkpoint, then k=1 versus BM25 versus none."),
    ("M-PERSONARAG", "PersonaRAG user agents", 1, "persona_pipeline vocabulary rerank is a different system", "Read the agent loop."),
    ("M-RAFT", "RAFT gold plus distractors", 1, "none", "Build distractors that are not the scored article."),
    ("M-DENSE", "Dense RAG control", 5, "EXP-20261114-004", "Keep as a no-new-retriever control."),
    ("M-LIGHTRAG", "LightRAG", 5, "F-REL on the October relabel adapter", "A checkpoint-250 cross is a separate later experiment."),
    ("M-ONTOLOGY", "Ontology RAG", 2, "ONT-01 contracts, zero admitted documents", "Human admission before retrieval."),
    ("M-LOGIC", "LOGIC planning", 7, "none", "Obtain the PDF. Do not invent a planner."),
    ("M-PERFINE", "PerFine profile-grounded refinement", 7, "none", "Obtain the PDF. Do not use a one-step critique."),
    ("M-ELICIT", "Style-eliciting prompts", 7, "none", "Obtain the PDF."),
    ("M-CHEN-PROMPT", "Chen 2024 prompt comparison", 2, "none", "Transcribe the three prompts before generation."),
    ("M-ZEROSTYLUS", "ZeroStylus hierarchical templates", 2, "none", "Extract the template procedure."),
    ("M-CPE-RL", "Critique-Post-Edit RL", 7, "none", "Obtain the PDF."),
    ("M-ASTRA", "ASTRAPOP tune then policy optimization", 1, "none", "Need meaning-preserving pairs and a reward."),
    ("M-DPO", "Preference optimization", 7, "EXP-20261115-008 and EXP-20261117-003 invalid", "Build a new pair file. Do not train on the invalid files."),
    ("M-LIU-PEFT", "Liu style PEFT and name masking", 1, "none", "Mask names only after the local method section is read."),
    ("M-PATEL", "Patel prompted style embeddings", 1, "none", "Read the embedding procedure. It is not the Wegmann model."),
    ("M-MIRALLES", "Miralles log-probability style transferability", 1, "none", "Evaluation only, after the scoring rule is copied."),
]
payload = {
    "checked": "2026-11-21",
    "library_pdfs": 119,
    "reference_adapter_sha256": "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed",
    "final_test_consumed": True,
    "wave_a_generated": False,
    "methods": [
        {
            "id": item[0],
            "name": item[1],
            "status": item[2],
            "existing_run": item[3],
            "next_prerequisite": item[4],
            "hypothesis": "A faithful version of this method changes October style or perspective relative to checkpoint 250 under one intervention.",
            "control": "Checkpoint 250, one-line prompt, retrieval off, unless the method's own paper requires a different no-intervention control.",
            "confirmation": "Paired interval on validation titles. The spent 32-topic test is not a development set.",
        }
        for item in rows
    ],
}
Path("research_campaign/METHOD_REGISTRY.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(len(payload["methods"]))
