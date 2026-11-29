"""Builds 05_perfine.ipynb: PerFine (Maram et al., AACL 2026) on checkpoint-250, adapted to Lemkin's blog corpus.

Implements the paper's loop (Sec. 3, Appendix A.3 prompts): profile retrieval -> profile-conditioned generation y0 -> structured
critic feedback (tone, vocabulary, sentence structure, topic) -> refinement -> optional knockout between the new and the previous
draft. T iterations, snapshots at 1, 3 and 5. Same-model configuration: the critic is the SAME weights with the adapter switched
off (the paper's "critic = generator" setting, Table 2), so one 4-bit 8B model is enough for a 16 GB GPU.
"""
import hashlib
import json
import pathlib

from llm_toolkit_cell import TOOLKIT

HERE = pathlib.Path(__file__).parent
PKG = HERE.parent
src = json.loads((HERE / "01_generate_drafts.ipynb").read_text(encoding="utf-8"))
by_name = {c["metadata"].get("name"): c for c in src["cells"] if c["cell_type"] == "code"}
DATA = PKG / "UPLOAD_TO_DRIVE" / "data"
RETR_SHA = hashlib.sha256((DATA / "retrieval_panel.json").read_bytes()).hexdigest()
CTRL_SHA = hashlib.sha256((DATA / "control_trimmed.jsonl").read_bytes()).hexdigest()

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text, name):
    CELLS.append({"cell_type": "code", "metadata": {"name": name}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


def reuse(name, edits=()):
    text = "".join(by_name[name]["source"])
    for old, new in edits:
        assert text.count(old) == 1, (name, text.count(old), old[:70])
        text = text.replace(old, new, 1)
    code(text, name)


md("""
# PerFine on checkpoint-250 (adapted to Lemkin's blogs)

Implements **PerFine** (Maram et al., AACL 2026, "Iterative Critique-Refine Framework for Enhancing LLM Personalization"):
retrieve the author's profile, write a draft, have a **critic** judge it on four criteria (tone, vocabulary, sentence structure,
topic), **refine**, and (default in the paper) use a **knockout** step that keeps the better of the new and previous draft.
Prompts are the paper's Appendix A.3 prompts with "review" changed to "blog post" and the rating and neighbour parts removed
(the paper's own email experiment also drops neighbours).

* **Profile** = the top `K_PROFILE` train-owned Lemkin blogs retrieved by Contriever for the title (computed on the laptop, in
  `data/retrieval_panel.json`). Validation and test blogs are never used. The critic never sees reference answers or scores.
* **Critic:** by default the paper's critic, Qwen2.5-14B-Instruct (4-bit), which also acts as the knockout judge (the paper's Table 2: a larger
  critic gives monotonically better results). `CRITIC_MODEL_ID = None` gives the same-model critic (checkpoint-250 weights, adapter off).
  The generator is always checkpoint-250.
* **Two chains** run from the same first draft: `plain` (always keep the refinement) and `ko` (knockout). Snapshots at T = 1, 3, 5.
  `plain` T=1 is the "one-step critique/revise" condition.
* `PROFILE_IN_GENERATOR = True` is the paper's setup (profile in the generation prompt). `False` is our adaptation: the generator
  keeps Kevin's one-line prompt (the adapter was trained on it) and the profile only goes to the critic; the first draft is then the
  existing trimmed checkpoint-250 control draft.

Everything is saved to Drive as it is produced (`calls.jsonl`), so a disconnect loses nothing: run all again to resume.
**How to run:** GPU runtime (L4 recommended), Runtime > Run all. First try `LIMIT_JOBS = 2` and `T = 1`.
""")

code(f'''
# ===== Settings you may change =====
DRIVE_FOLDER = "colab research"
PROFILE_IN_GENERATOR = True   # True = paper setup (profile in the generation prompt) | False = profile only in the critic
T = 5                         # refinement iterations (the paper's main setting is 5). Results are saved after iterations 1, 3 and 5
                              # (only those that are <= T, so T = 1 saves just iteration 1)
K_PROFILE = 4                 # top-k profile blogs (paper: 4)
PROFILE_WORDS = 450           # each profile blog is cut at a paragraph break near this length (blogs are longer than reviews)
SEEDS_USE = [260, 261]        # panel seeds to run ([260] = one draft per title = 12 drafts)
BATCH = 4                     # prompts per batch (lower it if the GPU runs out of memory)
REFINE_REP = 1.0              # repetition penalty for the refinement step (Kevin's panel value is 1.15; see the note below)
GUARD_MIN_RATIO = 0.5         # a refinement shorter than this fraction of the draft it revises is rejected (retried once, else kept)
CRITIC_MODEL_ID = "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"   # the paper's critic (Qwen2.5-14B-Instruct, here pre-quantised to 4-bit).
                              # None = same-model critic (checkpoint-250 weights with the adapter off). Needs about 16 GB of GPU memory in total (use an L4).
CRITIC_REVISION = "63af63299c76dc5f79e0b0801e11304f95760ec2"
RUN_NAME = None
LIMIT_JOBS = None             # number of DRAFTS (title x seed) to run; None = all

# ===== Fixed =====
ARM = "checkpoint250"
VARIANT = "perfine_" + ("pg" if PROFILE_IN_GENERATOR else "crit") + ("_q14" if CRITIC_MODEL_ID else "")
PANEL_FILE = "FROZEN_DIAGNOSTIC_PANEL.jsonl"
PANEL_SHA256 = "aa7542f30df0132c2250202fac5669b8855df182ec281e81af7613c00ef19344"
RETRIEVAL_FILE = "retrieval_panel.json"
RETRIEVAL_SHA256 = "{RETR_SHA}"
CONTROL_FILE = "control_trimmed.jsonl"
CONTROL_SHA256 = "{CTRL_SHA}"
BASE_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
BASE_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
ADAPTER_SHA256 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
# Decoding. Generation of the first draft uses Kevin's panel values. Refinement, critic and knockout use repetition penalty 1.0:
# the penalty would punish a revision for reusing words of the draft it is revising. The critic and knockout use the paper's 0.6.
GEN = dict(temp=0.7, top_p=0.9, rep=1.15)
REFINE = dict(temp=0.7, top_p=0.9, rep=REFINE_REP)
CRITIC = dict(temp=0.6, top_p=0.9, rep=1.0)
SNAPSHOTS = tuple(s for s in (1, 3, 5) if s <= T)
assert T >= 1 and SNAPSHOTS, "T must be at least 1"
''', "settings")

reuse("drive")
reuse("install")
reuse("verify", [(
    '''print("panel file OK:", PANEL_FILE)''',
    '''print("panel file OK:", PANEL_FILE)

# 3. Check the retrieval file and the control drafts.
for fname, want in ((RETRIEVAL_FILE, RETRIEVAL_SHA256), (CONTROL_FILE, CONTROL_SHA256)):
    assert (DATA / fname).is_file(), f"{fname} not found in {DATA}"
    got = sha256_file(DATA / fname)
    assert got == want, f"{fname} hash mismatch ({got[:16]}...)"
RETR = {{r["panel_id"]: r for r in json.loads((DATA / RETRIEVAL_FILE).read_text(encoding="utf-8"))["panel"]}}
CONTROL = {{json.loads(l)["id"]: json.loads(l) for l in open(DATA / CONTROL_FILE, encoding="utf-8") if l.strip()}}
print("retrieval OK:", len(RETR), "panel titles | control drafts OK:", len(CONTROL))'''.replace("{{", "{").replace("}}", "}"))])
reuse("panel")
reuse("tokenizer_helper")
reuse("load")

code(TOOLKIT, "toolkit")

code(r'''
# 4b. The critic model. The paper's critic is a separate, larger instruct model (Qwen2.5-14B-Instruct); the critic and the
# knockout judge both use it. With CRITIC_MODEL_ID = None they use checkpoint-250's weights with the adapter off instead.
CRITIC_ENGINE = "main"
if CRITIC_MODEL_ID:
    from transformers import AutoTokenizer
    if "critic_model_obj" not in globals():
        _compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        _q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=_compute)
        critic_tok = AutoTokenizer.from_pretrained(CRITIC_MODEL_ID, revision=CRITIC_REVISION)
        critic_model_obj = AutoModelForCausalLM.from_pretrained(CRITIC_MODEL_ID, revision=CRITIC_REVISION, quantization_config=_q, device_map="auto").eval()
    prepare_tokenizer(critic_tok)
    ENGINES["critic"] = (critic_model_obj, critic_tok)
    CRITIC_ENGINE = "critic"
    print("critic model loaded:", CRITIC_MODEL_ID, "| GPU memory in use: %.1f GB" % (torch.cuda.memory_allocated() / 1e9))
else:
    print("critic = checkpoint-250 weights with the adapter off (same-model setting)")
''', "critic_model")

code(r'''
# 3. Prompts: PerFine Appendix A.3 (Figures 6-9), "review" -> "blog post", no rating, no neighbour profile.
GEN_TEMPLATE = """Given a target author's past blog posts, your task is to write a blog post that the target author might write.

Below is the list of blog posts by the target author:
#Author Profile:
{profile}

Now, write the blog post from the target author, without any additional explanation, adhering to the following instructions.
- Analyze the target author's previous posts to capture their writing style, tone and content preferences.
- Generate a post that reflects how the target author would write about this topic, consistent with their past writing habits.
Use the format: 'Blog post:'.

{task}"""

REFINE_TEMPLATE = """{generation_prompt}

Your previously written blog post is:
{draft}

Your blog post has room for improvement. The feedback on your blog post from an expert is:
{feedback}

Based on the improvements suggested in the feedback, please improve your blog post, without any additional explanation.
Use the format: 'Blog post:'."""

CRITIC_TEMPLATE = """You are a Personalization Critic Module. Specifically, you will analyze blog posts written by an author. Your task is to evaluate how well the *Generated Output* is personalized for the Target Author and to give feedback along the specified criteria.

# Your Inputs
Query - The request for the blog post.
Generated Output - blog post to be evaluated.
Author Profile - past blog posts written by the target author.

# Feedback Criteria
- Tone Consistency: Does the tone and sentiment in the **Generated Output** align with the author's writing style?
- Vocabulary Match: Does the vocabulary level in the **Generated Output** align with that of the author?
- Sentence Structure: Are the sentence lengths, complexity, and syntactic structures in the **Generated Output** similar to those used by the author?
- Topic Relevance: Is the output content relevant to the query, free of off-topic information, and inclusive of important aspects?

# Analysis Strategy
- Analyze the author's writing style from the **Author Profile**. Your feedback for the first three criteria (Tone Consistency, Vocabulary Match, Sentence Structure) should solely be on style and should not include any content-related suggestions.
- Your feedback for the last criterion (Topic Relevance) should solely address the content and be grounded in the **Query**.
You can output 'No further improvement needed' along a criteria if the performance along the criteria is exceptional.

# Output Format
Return your output in the following JSON format:
{{
"Tone Consistency": **Feedback text**,
"Vocabulary Match": **Feedback text**,
"Sentence Structure": **Feedback text**,
"Topic Relevance": **Feedback text**
}}

## Test Inputs
#Query:
{task}
#Generated Output:
{draft}
#Author Profile:
{profile}

Your output should be a valid json object in ```json ``` block without any additional explanation."""

KNOCKOUT_TEMPLATE = """You are an impartial evaluator of style and content alignment. You will be evaluating a blog post written by an author. Below are samples of the author's writing, the input query, and two blog posts.

# Author's Writing:
{profile}

# Query:
{task}

# Blog Post A:
{a}

# Blog Post B:
{b}

# Task
Analyze the samples given under *Author's Writing* to identify the author's writing style. Determine which of the two blog posts is more likely to have been written by the author. Consider each post's similarity with regards to (1) tone (2) vocabulary level (3) sentence structure (4) avoidance of off-topic information (5) inclusion of information relevant to the query.

# Output Format:
You must return the winning option along with a brief explanation for your choice.
Your output should be a valid json object in ```json ``` block in following JSON format:
{{
"answer": <either A or B>,
"explanation": "...",
}}"""
CRITERIA = ("Tone Consistency", "Vocabulary Match", "Sentence Structure", "Topic Relevance")
''', "prompts")

code(r'''
# 4. Helpers: profile text, output cleaning, JSON parsing.
import re


def cut_paragraphs(text, max_words):
    kept, used = [], 0
    for para in text.split("\n"):
        n = len(para.split())
        if kept and used + n > max_words:
            break
        kept.append(para)
        used += n
    return "\n".join(kept).strip()


def profile_block(panel_id):
    items = RETR[panel_id]["retrieved"][:K_PROFILE]
    return "\n\n".join(f"SAMPLE {i + 1}:\n{cut_paragraphs(it['text'], PROFILE_WORDS)}" for i, it in enumerate(items))


def strip_format(text):
    text = text.strip()
    text = re.sub(r"(?i)^blog post\s*:\s*", "", text).strip()
    return text


def parse_json(text):
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S) or re.search(r"(\{.*\})", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except Exception:
        return None


def feedback_text(raw):
    """Turn the critic's JSON into the feedback string given to the generator; keep the raw text if it is not valid JSON."""
    obj = parse_json(raw)
    if isinstance(obj, dict) and any(k in obj for k in CRITERIA):
        return "\n".join(f"- {k}: {obj[k]}" for k in CRITERIA if k in obj), True
    return raw.strip()[:2500], False


def knockout_answer(raw):
    obj = parse_json(raw)
    if isinstance(obj, dict) and str(obj.get("answer", "")).strip().upper()[:1] in ("A", "B"):
        return str(obj["answer"]).strip().upper()[:1]
    m = re.search(r'"?answer"?\s*[:=]\s*"?([ABab])\b', raw)
    return m.group(1).upper() if m else None
''', "helpers")

code(r'''
# 5. Run the loop for all drafts at once, stage by stage. Everything is cached on Drive, so run-all resumes.
JOBS = [(row, seed) for row in PANEL for seed in SEEDS_USE]
if LIMIT_JOBS:
    JOBS = JOBS[:LIMIT_JOBS]
TASK = {row["id"]: row["prompt"] for row in PANEL}
print(f"{len(JOBS)} drafts | T = {T} | profile in generator: {PROFILE_IN_GENERATOR} | cache {len(CACHE)} calls")


def gen_prompt(row):
    if not PROFILE_IN_GENERATOR:
        return TASK[row["id"]]                                   # Kevin's one-line prompt, unchanged
    return GEN_TEMPLATE.format(profile=profile_block(row["id"]), task=TASK[row["id"]])


def task_dict(kind, prompt, adapter, max_new, seed, p):
    engine = CRITIC_ENGINE if kind in ("critic", "knockout") else "main"      # critic and knockout judge use the critic model
    return {"kind": kind, "prompt": prompt, "adapter": adapter, "max_new": max_new, "seed": seed, "engine": engine, **p}


# ---- first draft y0 ----
if PROFILE_IN_GENERATOR:
    res = run_tasks([task_dict("gen", gen_prompt(r), True, MAX_NEW_TOKENS, s, GEN) for r, s in JOBS])
    Y0 = [{"text": strip_format(x["text"]), "stop_reason": x["stop_reason"], "new_tokens": x["new_tokens"]} for x in res]
else:
    Y0 = [{"text": CONTROL[f"{r['id']}|seed{s}"]["text"], "stop_reason": CONTROL[f"{r['id']}|seed{s}"].get("stop_reason"),
           "new_tokens": CONTROL[f"{r['id']}|seed{s}"].get("new_tokens")} for r, s in JOBS]

chains = {c: [y["text"] for y in Y0] for c in ("plain", "ko")}
LOG = {c: [[] for _ in JOBS] for c in chains}                  # per chain, per draft: one record per iteration
SNAP = {}                                                     # (chain, t) -> list of texts

for t in range(1, T + 1):
    print(f"--- iteration {t} of {T} ---")
    # critic feedback for both chains (identical drafts are one call)
    crit_tasks, crit_index = [], []
    for c in chains:
        for j, (row, seed) in enumerate(JOBS):
            crit_tasks.append(task_dict("critic", CRITIC_TEMPLATE.format(task=TASK[row["id"]], draft=chains[c][j],
                                                                          profile=profile_block(row["id"])), False, 700, seed, CRITIC))
            crit_index.append((c, j))
    crit = run_tasks(crit_tasks)
    fb = {k: feedback_text(r["text"]) for k, r in zip(crit_index, crit)}
    # refinement
    ref_tasks = []
    for (c, j), r in zip(crit_index, crit):
        row, seed = JOBS[j]
        ref_tasks.append(task_dict("refine", REFINE_TEMPLATE.format(generation_prompt=gen_prompt(row), draft=chains[c][j],
                                                                    feedback=fb[(c, j)][0]), True, MAX_NEW_TOKENS, seed, REFINE))
    ref = run_tasks(ref_tasks)
    # validity guard: a refinement that collapses to a fragment is retried once (new seed), else the previous draft is kept
    def too_short(new, old):
        return len(new.split()) < GUARD_MIN_RATIO * len(old.split())
    refined, refined_stop, guard_note = {}, {}, {}
    retry_tasks, retry_keys = [], []
    for k, r, tsk in zip(crit_index, ref, ref_tasks):
        new = strip_format(r["text"])
        refined[k], refined_stop[k], guard_note[k] = new, r["stop_reason"], None
        if too_short(new, chains[k[0]][k[1]]):
            retry_tasks.append(dict(tsk, seed=tsk["seed"] + 1000))
            retry_keys.append(k)
    if retry_tasks:
        for k, r in zip(retry_keys, run_tasks(retry_tasks)):
            new = strip_format(r["text"])
            if too_short(new, chains[k[0]][k[1]]):
                refined[k], refined_stop[k], guard_note[k] = chains[k[0]][k[1]], "guard_kept_previous", "rejected twice: kept previous"
            else:
                refined[k], refined_stop[k], guard_note[k] = new, r["stop_reason"], "first try too short: retry used"
    # knockout for the ko chain: new draft against the draft it was refined from
    ko_tasks, ko_pos, ko_info = [], [], {}
    for j, (row, seed) in enumerate(JOBS):
        prev, new = chains["ko"][j], refined[("ko", j)]
        new_is_a = int(hashlib.sha256(f"{row['id']}|{seed}|{t}".encode()).hexdigest(), 16) % 2 == 0   # position balanced, seeded
        ko_info[j] = new_is_a
        if new == prev:                                                  # nothing to compare (the guard kept the previous draft)
            continue
        a, b = (new, prev) if new_is_a else (prev, new)
        ko_tasks.append(task_dict("knockout", KNOCKOUT_TEMPLATE.format(profile=profile_block(row["id"]), task=TASK[row["id"]], a=a, b=b),
                                  False, 250, seed, CRITIC))
        ko_pos.append(j)
    ko = dict(zip(ko_pos, run_tasks(ko_tasks))) if ko_tasks else {}
    for j in range(len(JOBS)):
        r = ko.get(j)
        new_is_a = ko_info[j]
        ans = knockout_answer(r["text"]) if r else None
        prev, new = chains["ko"][j], refined[("ko", j)]
        winner = prev if ans is None else (new if (ans == "A") == new_is_a else prev)    # unparseable answer keeps the previous draft
        LOG["ko"][j].append({"t": t, "feedback": fb[("ko", j)][0], "feedback_json_ok": fb[("ko", j)][1], "refined": new,
                             "refined_stop": refined_stop[("ko", j)], "guard": guard_note[("ko", j)],
                             "knockout_raw": (r["text"] if r else None), "knockout_answer": ans,
                             "new_is_a": new_is_a, "kept": "new" if winner is new else "previous", "winner_words": len(winner.split())})
        chains["ko"][j] = winner
    for j in range(len(JOBS)):
        LOG["plain"][j].append({"t": t, "feedback": fb[("plain", j)][0], "feedback_json_ok": fb[("plain", j)][1],
                                "refined": refined[("plain", j)], "refined_stop": refined_stop[("plain", j)],
                                    "guard": guard_note[("plain", j)]})
        chains["plain"][j] = refined[("plain", j)]
    for c in chains:
        SNAP[(c, t)] = list(chains[c])
    print("tokens so far:", {k: (v["calls"], v["new_tokens"]) for k, v in cost_summary().items()})
print("finished the loop")
''', "loop")

code(r'''
# 6. Write one drafts file per condition (in the same format the scorer reads) plus the full trace and a manifest.
import statistics

STOP = {}
def write_condition(name, texts, stops=None):
    rows = []
    for j, ((row, seed), text) in enumerate(zip(JOBS, texts)):
        rows.append({"id": f"{row['id']}|seed{seed}", "panel_id": row["id"], "group_id": row["group_id"], "title": row["title"],
                     "arm": name, "prompt": TASK[row["id"]], "text": text, "words": len(text.split()), "seed": seed,
                     "stop_reason": (stops[j] if stops else None), "variant": VARIANT})
    d = OUT / name
    d.mkdir(exist_ok=True)
    (d / "drafts.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return rows

written = []
if PROFILE_IN_GENERATOR:
    write_condition("profile_gen_T0", [y["text"] for y in Y0], [y["stop_reason"] for y in Y0]); written.append("profile_gen_T0")
else:
    write_condition("control_T0", [y["text"] for y in Y0], [y["stop_reason"] for y in Y0]); written.append("control_T0")
for (c, t), texts in sorted(SNAP.items()):
    if t in SNAPSHOTS:
        stops = [LOG[c][j][t - 1]["refined_stop"] if (c == "plain" or LOG[c][j][t - 1]["kept"] == "new") else None for j in range(len(JOBS))]
        write_condition(f"perfine_{c}_T{t}", texts, stops); written.append(f"perfine_{c}_T{t}")

trace = [{"id": f"{row['id']}|seed{seed}", "y0": Y0[j], "plain": LOG["plain"][j], "ko": LOG["ko"][j]} for j, (row, seed) in enumerate(JOBS)]
(OUT / "trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")

kept_new = sum(rec["kept"] == "new" for j in range(len(JOBS)) for rec in LOG["ko"][j])
total_ko = sum(len(LOG["ko"][j]) for j in range(len(JOBS)))
json_ok = sum(rec["feedback_json_ok"] for c in LOG for j in range(len(JOBS)) for rec in LOG[c][j])
total_fb = sum(len(LOG[c][j]) for c in LOG for j in range(len(JOBS)))
cost = cost_summary()
print("conditions written:", written)
guards = sum(1 for c in LOG for j in range(len(JOBS)) for rec in LOG[c][j] if rec.get("guard"))
print(f"knockout kept the NEW draft in {kept_new} of {total_ko} comparisons | critic JSON parsed in {json_ok} of {total_fb} | guard fired {guards} times")
print("cost by call type (calls, prompt tokens, new tokens, seconds):")
for k, v in cost.items():
    print(f"  {k:9s} {v['calls']:5d} {v['prompt_tokens']:9d} {v['new_tokens']:8d} {v['seconds']:8.0f}")
manifest = {
    "run": RUN, "variant": VARIANT, "method": "PerFine (Maram et al., AACL 2026), adapted to a single-author blog corpus",
    "profile_in_generator": PROFILE_IN_GENERATOR, "T": T, "snapshots": list(SNAPSHOTS), "k_profile": K_PROFILE, "profile_words": PROFILE_WORDS,
    "seeds": SEEDS_USE, "n_drafts": len(JOBS), "conditions": written,
    "retrieval_sha256": RETRIEVAL_SHA256, "control_sha256": CONTROL_SHA256, "panel_sha256": PANEL_SHA256,
    "retriever": "Contriever (facebook/contriever), top-k over train-owned blogs only (computed on the laptop)",
    "generator": "checkpoint-250 (adapter on)", "critic_and_knockout_judge": (f"{CRITIC_MODEL_ID} @ {CRITIC_REVISION} (4-bit)" if CRITIC_MODEL_ID else "same weights, adapter off (paper's same-model setting)"),
    "decoding": {"gen": GEN, "refine": REFINE, "critic": CRITIC}, "batch_size": BATCH, "guard_min_ratio": GUARD_MIN_RATIO,
    "guard_events": sum(1 for c in LOG for j in range(len(JOBS)) for rec in LOG[c][j] if rec.get("guard")),
    "cost": cost, "knockout_kept_new": f"{kept_new}/{total_ko}", "critic_json_ok": f"{json_ok}/{total_fb}",
    "deviations": [
        ("Critic and knockout judge: Qwen2.5-14B-Instruct as in the paper, but the pre-quantised 4-bit build from unsloth (the paper used full precision with vLLM)." if CRITIC_MODEL_ID
         else "Same-model critic (adapter off) instead of Qwen2.5-14B; the paper reports this configuration in Table 2."),
        "Blog prompts: 'review' -> 'blog post', rating and neighbour profile removed (the paper's CMCC email experiment also has no neighbours).",
        "Profile blogs are cut to PROFILE_WORDS words each; the paper's reviews are short.",
        "Topic Relevance is grounded in the query only (the paper grounds it in neighbour reviews).",
        "Knockout answer position (A/B) is balanced by a seeded hash; the paper does not say. An unparseable answer keeps the previous draft.",
        "Repetition penalty REFINE_REP for refinement (1.0 by default) and 1.0 for critic and knockout; the first draft uses Kevin's 1.15.",
        "Validity guard (not in the paper): a refinement shorter than GUARD_MIN_RATIO x the draft it revises is retried once with a new seed, else the previous draft is kept. It looks only at text length, never at scores.",
        "Knockout is skipped when the new and previous drafts are identical.",
        "Batched sampling: one random seed per batch, so drafts are not bit-identical to single-prompt runs.",
        "max_new_tokens 2008 (blog) instead of the paper's 512 (reviews)."],
    "split_used": "validation panel titles only; profile = train-owned blogs; no reference answers or scores reach the critic",
    "metrics": None,
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("saved:", OUT)
''', "summary")

nb = {"cells": CELLS, "metadata": src["metadata"], "nbformat": 4, "nbformat_minor": 5}
out = HERE / "05_perfine.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "with", len(CELLS), "cells | retrieval", RETR_SHA[:12], "| control", CTRL_SHA[:12])
