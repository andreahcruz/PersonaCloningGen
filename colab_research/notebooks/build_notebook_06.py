"""Builds 06_logic.ipynb: LOGIC (Liu et al., Findings of EMNLP 2025, "Long-form Outline Generation via Imitative and Critical
Self-refinement") on checkpoint-250, adapted from Wikipedia outlines to Jason Lemkin's blog posts.

LOGIC (paper, Sec. 3 and Appendix D, Listings 1-8, Algorithms 1-2) produces an OUTLINE, not an article:
  1. planning list (one plan line per section)                     -> serial draft outline of each section (previous sections as context)
  2. modular article premise (definition, background, events, significance -> polish -> refine with the draft outline)
  3. outlines of related entities (Wikipedia in the paper; here the heading outlines of the most similar train-owned Lemkin blogs)
  4. per section: imitative refinement from the related outlines, then critic feedback (3 pieces) applied one at a time
     (Llama-3.1-8B was best at 3 refinement iterations in the paper)
The paper evaluates outlines only (Prometheus rubric, heading recall). Turning the outline into an article is described in one
paragraph (Sec. 3.6), so the writing step here is ours: checkpoint-250 gets Kevin's one-line prompt plus the outline.
Planner, premise writer and critic = the base model (checkpoint-250's weights with the adapter off), which is the paper's zero-shot
Llama-3.1-8B-Instruct setting. Only the writer uses the adapter.

An ablation ladder shows which stage pays: simple (one-call outline) < draft (stage 1) < imitate (stages 1-3, no feedback) < logic (all).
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
# LOGIC on checkpoint-250 (outline first, then write)

Implements **LOGIC** (Liu et al., Findings of EMNLP 2025): plan -> serial section outlines -> modular premise -> outlines of
related pieces for imitation -> critic feedback and refinement of each section outline. The paper builds Wikipedia outlines; this
notebook adapts every stage to **Jason Lemkin's blog posts** and then lets **checkpoint-250 write the post** from the outline.

* **Planner, premise writer, critic = the base model** (same weights, adapter off): the paper's zero-shot Llama-3.1-8B-Instruct setting.
  **Writer = checkpoint-250** with Kevin's one-line prompt plus the outline.
* **Related outlines** = heading outlines of the `K_RELATED` most similar *train-owned* Lemkin blogs (Contriever, computed on the laptop in
  `data/retrieval_panel.json`). Validation and test blogs are never used. The critic never sees reference answers or scores.
* **Ablation ladder** (each condition is written by the same writer and saved separately):
  `simple` one-call outline | `draft` planning list + serial section outlines | `imitate` + premise + related outlines |
  `logic` + critic feedback (`M_FEEDBACK` rounds per section). The existing control drafts (no outline) are the baseline.
* Every call is cached on Drive (`calls.jsonl`): a disconnect loses nothing, run all again to resume. Tokens, calls and seconds per stage are in `manifest.json`.

**How to run:** GPU runtime (a T4 is enough: one 4-bit 8B model), Runtime > Run all. First try `LIMIT_JOBS = 4`.
""")

code(f'''
# ===== Settings you may change =====
DRIVE_FOLDER = "colab research"
CONDITIONS = ["simple", "draft", "imitate", "logic"]   # which outline conditions to write articles for
K_RELATED = 3                 # related train-blog outlines shown to the model (paper: outlines of related entities)
M_FEEDBACK = 3                # feedback pieces applied per section (paper: 3 iterations is best for Llama-3.1-8B)
MAX_SECTIONS = 7              # a Lemkin post has about 6 heading-like lines (median in the train set); the paper's Wikipedia outlines have 8-15
PLAN_TEMP = 1.0               # planner, premise and critic temperature (paper: temperature 1.0, top-p 0.9)
SEEDS_USE = [260, 261]        # panel seeds to run ([260] = one draft per title = 12 drafts)
BATCH = 4                     # prompts per batch (lower it if the GPU runs out of memory)
RUN_NAME = None
LIMIT_JOBS = None             # number of DRAFTS (title x seed) to run; None = all

# ===== Fixed =====
ARM = "checkpoint250"
VARIANT = "logic"
PANEL_FILE = "FROZEN_DIAGNOSTIC_PANEL.jsonl"
PANEL_SHA256 = "aa7542f30df0132c2250202fac5669b8855df182ec281e81af7613c00ef19344"
RETRIEVAL_FILE = "retrieval_panel.json"
RETRIEVAL_SHA256 = "{RETR_SHA}"
CONTROL_FILE = "control_trimmed.jsonl"
CONTROL_SHA256 = "{CTRL_SHA}"
BASE_MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
BASE_REVISION = "f15c379fb32bb402fa06a7ae9aecb1febf4b79ec"
ADAPTER_SHA256 = "11af8df642ec0d695398a8418da9e1a1598acd6f2c6bc21a1097f12257b4e6ed"
assert set(CONDITIONS) <= {{"simple", "draft", "imitate", "logic"}} and CONDITIONS, "unknown condition"
assert M_FEEDBACK >= 1 and K_RELATED >= 1 and MAX_SECTIONS >= 3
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
# 5. Prompts. LOGIC Appendix D, Listings 1-8 and Algorithm 2, with "Wikipedia page" -> "blog post by Jason Lemkin".
# Differences are listed in the manifest: flat outlines (## section, - points), a blog-shaped premise, no Wikipedia example.
PLAN_TEMPLATE = """You are planning a blog post by Jason Lemkin (founder of SaaStr), who writes direct, first-person, practical posts for SaaS founders.
The topic you want to write about: {title}

Write a detailed outline plan for the blog post. Write one line per section, between 4 and 7 sections, in this format:
Section title: one sentence on what this section argues, shows or tells.
Do not number the lines. Do not add sections such as References or External links. Do not include other information."""

SECTION_FORMAT = """Here is the format of your writing:
1. The first line is "## Section title" (the section title must differ from the topic).
2. Then write 2 to 4 lines that start with "- ". Each is one concrete point, claim, example or piece of advice for this section.
3. Do not include other information."""

SIMPLE_TEMPLATE = """Write an outline for a blog post by Jason Lemkin (founder of SaaStr) on this topic: {title}
Write 4 to 7 sections. For each section write "## Section title" and then 2 to 4 lines that start with "- ", each one concrete point for that section.
Do not include other information."""

DRAFT_TEMPLATE = """Write a detailed outline for this section of a blog post by Jason Lemkin, based on the topic and the outline plan for the blog post.

{section_format}

The topic you want to write about: {title}
The outline plan for this section:
{plan}
The previous sections' outlines:
{previous}"""

PREMISE_DRAFT = """Write one paragraph that states what a blog post by Jason Lemkin on this topic would be about. Please only output one paragraph.
The topic you want to write about: {title}"""
PREMISE_D = """In two or three sentences, state the core claim or thesis that a blog post by Jason Lemkin on this topic should make.
The topic you want to write about: {title}"""
PREMISE_B = """In two or three sentences, describe the background: the situation, market conditions or problem that founders face on this topic.
The topic you want to write about: {title}
The core claim: {d}"""
PREMISE_E = """In two or three sentences, name the concrete examples, stories or events from the SaaS world that such a blog post could use.
The topic you want to write about: {title}
The core claim: {d}
The background: {b}"""
PREMISE_S = """In two or three sentences, say why this matters to a founder and what practical takeaway the reader should leave with.
The topic you want to write about: {title}
The core claim: {d}
The background: {b}
The examples: {e}"""
PREMISE_POLISH = """Polish a premise for the blog post. Please polish the draft premise to include more information based on the given topic, core claim, background, examples and takeaway. Please only output one paragraph. Do not include other information.
The draft premise: {pd}
The topic you want to write about: {title}
The core claim: {d}
The background: {b}
The examples: {e}
The takeaway: {s}"""
PREMISE_REFINE = """Refine a premise for the blog post. Please refine the draft premise to include more information based on the given topic and the outline for the blog post. The premise should cover the main claim, the background, the examples and the takeaway. Please only output one paragraph. Do not include other information.
The topic you want to write about: {title}
The draft premise for the blog post: {premise}
The outline for the blog post:
{page}"""

IMITATE_TEMPLATE = """Improve a detailed outline for this section of the blog post. You already have a draft outline for this section that covers the general points. Please improve it based on the premise for the blog post, the draft outline for the blog post, and the structure you can learn from the outlines of related posts by the same author, to make it more concrete and informative, but you should still use the draft outline for this section as the main body.

{section_format}

The topic you want to write about: {title}
The premise for the blog post: {premise}
Related posts by the same author (their outlines):
{related}
The previous sections' outlines:
{previous}
The draft outline for the blog post:
{page}
The draft outline for this section of the blog post:
{section}"""

CRITIC_TEMPLATE = """Provide three pieces of feedback to refine the outline for this section of the blog post. You already have a draft outline for this section that covers the general points. Please provide three pieces of feedback to refine the outline based on the draft outline for the blog post, and the information learned from the outlines of related posts by the same author, to make it more concrete and informative.

Here is the format of your writing:
1. Please return it in JSON format, not markdown format, such as {{"feedback 1": "content", "feedback 2": "content", "feedback 3": "content"}}.
2. Each feedback should occupy a separate line.
3. Please refer to the example, do not include other information.
## example
{{
"feedback 1": "The second point is vague. Replace it with a concrete example, such as a specific number or a company stage, so a founder can act on it.",
"feedback 2": "Add a point that states the opposite view and why it is wrong, because the section currently only argues one side.",
"feedback 3": "The last point repeats the first. Replace it with a practical next step the reader can take this week."
}}

The topic you want to write about: {title}
Related posts by the same author (their outlines):
{related}
The previous sections' outlines:
{previous}
The draft outline for the blog post:
{page}
The draft outline for this section of the blog post:
{section}"""

REFINE_TEMPLATE = """Refine a detailed outline for this section of the blog post based on the feedback. You already have a draft outline for this section that covers the general points. Please improve it based on the feedback and the information learned from the outlines of related posts by the same author, to make it more concrete and informative, but you should still use the draft outline for this section as the main body.

{section_format}

The topic you want to write about: {title}
Related posts by the same author (their outlines):
{related}
The feedback to refine the outline for this section:
{feedback}
The draft outline for this section of the blog post:
{section}"""

# Writer: Kevin's one-line prompt plus the outline (checkpoint-250 was trained on the one-line prompt alone).
WRITER_TEMPLATE = """{task}

Outline to follow:
{outline}"""
''', "prompts")

code(r'''
# 6. Helpers: parsing, rendering, related outlines.
import re

BAD_TITLES = ("references", "external links", "see also", "further reading", "notes")


def clean(text):
    return re.sub(r"```[a-z]*", "", text).strip()


def parse_plan(text):
    """Lines 'Section title: what it argues' -> [(title, plan)]."""
    plans = []
    for line in clean(text).split("\n"):
        s = re.sub(r"^[\s>*#\-\d.)(]+", "", line).replace("**", "").strip()
        if ":" not in s:
            continue
        title, body = s.split(":", 1)
        title, body = title.strip(" *_\"'"), body.strip()
        if not (1 <= len(title.split()) <= 10) or len(body.split()) < 3 or title.lower() in BAD_TITLES:
            continue
        plans.append((title, body))
    return plans[:MAX_SECTIONS]


def parse_sections(text):
    """'# or ## Title' starts a section; '-', '*', bullets and '###' lines are its points."""
    secs, cur = [], None
    for line in clean(text).split("\n"):
        s = line.strip()
        if not s:
            continue
        m = re.match(r"^#{1,2}\s+(.*)$", s)
        if m:
            cur = {"title": m.group(1).strip(" *"), "points": []}
            secs.append(cur)
            continue
        m = re.match(r"^(?:[-*•]|#{3,6})\s+(.*)$", s)
        if m and cur is not None:
            p = m.group(1).strip(" *")
            if p:
                cur["points"].append(p)
    return [s for s in secs if s["title"] and s["title"].lower() not in BAD_TITLES]


def first_section(text, max_points):
    s = parse_sections(text)
    if s and s[0]["points"]:
        return {"title": s[0]["title"], "points": s[0]["points"][:max_points]}
    return None


def sec_text(sec):
    return "\n".join([f"## {sec['title']}"] + [f"- {p}" for p in sec["points"]])


def page_text(secs):
    return "\n".join(sec_text(s) for s in secs) if secs else "(none, this is the first section)"


def render(secs, max_words=330):
    """Compact outline for the writer prompt: numbered section titles, up to 3 points each; fewer points if it is too long."""
    for k in (3, 2, 1, 0):
        lines = []
        for i, s in enumerate(secs, 1):
            lines.append(f"{i}. {s['title']}")
            lines += [f"   - {p}" for p in s["points"][:k]]
        text = "\n".join(lines)
        if len(text.split()) <= max_words:
            return text
    return text


def related_block(panel_id):
    """Outlines of the most similar train-owned Lemkin posts (the paper's 'outlines of related entities')."""
    out = []
    for it in RETR[panel_id]["retrieved"]:
        if len(it["outline"]) >= 3:
            out.append(f"Related post: {it['title']}\n" + "\n".join(f"- {h}" for h in it["outline"][:10]))
        if len(out) == K_RELATED:
            break
    return "\n\n".join(out) if out else "(no related outlines available)"


def parse_json(text):
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S) or re.search(r"(\{.*\})", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except Exception:
        return None


def parse_feedback(text):
    obj, out = parse_json(text), []
    if isinstance(obj, dict):
        for k in sorted(obj, key=str):
            if str(k).lower().startswith("feedback") and isinstance(obj[k], str) and len(obj[k].split()) >= 4:
                out.append(obj[k].strip())
    if not out:
        out = [m.strip() for m in re.findall(r'"?feedback\s*\d"?\s*:\s*"([^"]{15,})"', text)]
    return out[:M_FEEDBACK]
''', "helpers")

code(r'''
# 7. The pipeline. Every stage runs for all drafts at once (batched), sections are processed serially because section i
# needs the finished outlines of sections 1..i-1 (paper, Sec. 3.2).
JOBS = [(row, seed) for row in PANEL for seed in SEEDS_USE]
if LIMIT_JOBS:
    JOBS = JOBS[:LIMIT_JOBS]
N = len(JOBS)
TASK = {row["id"]: row["prompt"] for row in PANEL}
TITLE = {j: JOBS[j][0]["title"] for j in range(N)}
PID = {j: JOBS[j][0]["id"] for j in range(N)}
PLAN = dict(temp=PLAN_TEMP, top_p=0.9, rep=1.0)                    # planner, premise, critic (paper: temperature 1.0, top-p 0.9)
GEN = dict(temp=TEMPERATURE, top_p=TOP_P, rep=REPETITION_PENALTY)  # writer: Kevin's panel values
print(f"{N} drafts | conditions {CONDITIONS} | K_RELATED {K_RELATED} | M_FEEDBACK {M_FEEDBACK} | cache {len(CACHE)} calls")

FALLBACKS = []


def note(j, what):
    FALLBACKS.append({"draft": f"{PID[j]}|seed{JOBS[j][1]}", "what": what})


def task_dict(kind, prompt, adapter, max_new, seed, p):
    return {"kind": kind, "prompt": prompt, "adapter": adapter, "max_new": max_new, "seed": seed, "engine": "main", **p}


def stage(kind, prompts, max_new, adapter=False, params=None):
    """prompts: {draft index: prompt}. Returns {draft index: cached row}."""
    idx = sorted(prompts)
    if not idx:
        return {}
    rows = run_tasks([task_dict(kind, prompts[j], adapter, max_new, JOBS[j][1], params or PLAN) for j in idx])
    return dict(zip(idx, rows))


def txt(rows):
    return {j: r["text"].strip() for j, r in rows.items()}


RELATED = {j: related_block(PID[j]) for j in range(N)}
need_logic = any(c in CONDITIONS for c in ("draft", "imitate", "logic"))

# ---- simple outline (one call). Also the fallback when a longer pipeline cannot be parsed. ----
simple_raw = txt(stage("simple_outline", {j: SIMPLE_TEMPLATE.format(title=TITLE[j]) for j in range(N)}, 450))
SIMPLE = {}
for j in range(N):
    secs = parse_sections(simple_raw[j])
    if len(secs) < 3:
        note(j, "simple outline not parseable: raw lines used")
        secs = [{"title": l.strip("#-* "), "points": []} for l in simple_raw[j].split("\n") if l.strip()]
    SIMPLE[j] = secs[:MAX_SECTIONS]
print("simple outlines done")

PLANS, DRAFT, PREMISE, IMIT, LOGIC_OUT, TRACE = {}, {}, {}, {}, {}, {}
if need_logic:
    # ---- stage 1: planning list, then serial draft outline of each section ----
    plan_raw = txt(stage("plan", {j: PLAN_TEMPLATE.format(title=TITLE[j]) for j in range(N)}, 300))
    PLANS = {j: parse_plan(plan_raw[j]) for j in range(N)}
    OK = [j for j in range(N) if len(PLANS[j]) >= 3]
    for j in range(N):
        if j not in OK:
            note(j, "planning list not parseable (fewer than 3 sections): simple outline used for draft/imitate/logic")
    DRAFT = {j: [] for j in OK}
    for i in range(MAX_SECTIONS):
        act = [j for j in OK if len(PLANS[j]) > i]
        out = txt(stage("draft_outline", {j: DRAFT_TEMPLATE.format(section_format=SECTION_FORMAT, title=TITLE[j],
                         plan=f"{PLANS[j][i][0]}: {PLANS[j][i][1]}", previous=page_text(DRAFT[j])) for j in act}, 200))
        for j in act:
            sec = first_section(out[j], 4)
            if sec is None:
                note(j, f"draft outline of section {i + 1} not parseable: plan line used")
                sec = {"title": PLANS[j][i][0], "points": [PLANS[j][i][1]]}
            DRAFT[j].append(sec)
        print(f"  draft outline: section {i + 1} done for {len(act)} drafts")

    if "imitate" in CONDITIONS or "logic" in CONDITIONS:
        # ---- stage 2: modular premise (Algorithm 2) ----
        pd = txt(stage("premise", {j: PREMISE_DRAFT.format(title=TITLE[j]) for j in OK}, 200))
        d = txt(stage("premise", {j: PREMISE_D.format(title=TITLE[j]) for j in OK}, 160))
        b = txt(stage("premise", {j: PREMISE_B.format(title=TITLE[j], d=d[j]) for j in OK}, 160))
        e = txt(stage("premise", {j: PREMISE_E.format(title=TITLE[j], d=d[j], b=b[j]) for j in OK}, 160))
        s_ = txt(stage("premise", {j: PREMISE_S.format(title=TITLE[j], d=d[j], b=b[j], e=e[j]) for j in OK}, 160))
        pol = txt(stage("premise", {j: PREMISE_POLISH.format(title=TITLE[j], pd=pd[j], d=d[j], b=b[j], e=e[j], s=s_[j]) for j in OK}, 220))
        PREMISE = txt(stage("premise", {j: PREMISE_REFINE.format(title=TITLE[j], premise=pol[j], page=page_text(DRAFT[j])) for j in OK}, 220))
        print("premise done")

        # ---- stages 3-4: imitative refinement of each section outline, with or without critic feedback ----
        def run_chain(feedback):
            kind = "imitate_logic" if feedback else "imitate_nofb"
            chain = {j: [] for j in OK}
            trace = {j: [] for j in OK}
            for i in range(MAX_SECTIONS):
                act = [j for j in OK if len(DRAFT[j]) > i]
                out = txt(stage(kind, {j: IMITATE_TEMPLATE.format(section_format=SECTION_FORMAT, title=TITLE[j], premise=PREMISE[j],
                                 related=RELATED[j], previous=page_text(chain[j]), page=page_text(DRAFT[j]),
                                 section=sec_text(DRAFT[j][i])) for j in act}, 220))
                cur, rec = {}, {}
                for j in act:
                    sec = first_section(out[j], 5)
                    if sec is None:
                        note(j, f"{kind} section {i + 1} not parseable: draft section kept")
                        sec = DRAFT[j][i]
                    cur[j] = sec
                    rec[j] = {"draft": DRAFT[j][i], "imitated": sec, "feedback": [], "after_feedback": []}
                if feedback:
                    fbo = txt(stage("critic", {j: CRITIC_TEMPLATE.format(title=TITLE[j], related=RELATED[j], previous=page_text(chain[j]),
                                     page=page_text(DRAFT[j]), section=sec_text(cur[j])) for j in act}, 400))
                    fbs = {j: parse_feedback(fbo[j]) for j in act}
                    for j in act:
                        rec[j]["feedback"] = fbs[j]
                        if not fbs[j]:
                            note(j, f"critic feedback of section {i + 1} not parseable: no refinement")
                    for k in range(M_FEEDBACK):
                        a2 = [j for j in act if len(fbs[j]) > k]
                        if not a2:
                            break
                        out = txt(stage("refine_outline", {j: REFINE_TEMPLATE.format(section_format=SECTION_FORMAT, title=TITLE[j],
                                         related=RELATED[j], feedback=fbs[j][k], section=sec_text(cur[j])) for j in a2}, 220))
                        for j in a2:
                            sec = first_section(out[j], 5)
                            if sec is None:
                                note(j, f"refine_outline step {k + 1} of section {i + 1} not parseable: previous kept")
                            else:
                                cur[j] = sec
                        for j in a2:
                            rec[j]["after_feedback"].append(cur[j])
                for j in act:
                    chain[j].append(cur[j])
                    trace[j].append(rec[j])
                print(f"  {kind}: section {i + 1} done for {len(act)} drafts")
            return chain, trace

        if "imitate" in CONDITIONS:
            IMIT, tr = run_chain(False)
            TRACE["imitate"] = tr
        if "logic" in CONDITIONS:
            LOGIC_OUT, tr = run_chain(True)
            TRACE["logic"] = tr


def outline_for(cond, j):
    if cond == "simple" or j not in DRAFT:
        return SIMPLE[j]
    return {"draft": DRAFT, "imitate": IMIT, "logic": LOGIC_OUT}[cond][j]


# ---- writing: checkpoint-250 writes the post from the outline ----
ARTICLES, OUTLINES = {}, {}
for cond in CONDITIONS:
    OUTLINES[cond] = {j: outline_for(cond, j) for j in range(N)}
    rows = stage(f"write_{cond}", {j: WRITER_TEMPLATE.format(task=TASK[PID[j]], outline=render(OUTLINES[cond][j])) for j in range(N)},
                 MAX_NEW_TOKENS, adapter=True, params=GEN)
    ARTICLES[cond] = rows
    print(f"written: {cond}")
print("finished the pipeline")
''', "loop")

code(r'''
# 8. Save every condition as drafts.jsonl (same format as the other arms), plus outlines, trace, manifest.
def write_condition(name, items):
    rows = []
    for j, (text, stop) in enumerate(items):
        row, seed = JOBS[j]
        rows.append({"id": f"{row['id']}|seed{seed}", "panel_id": row["id"], "group_id": row["group_id"], "title": row["title"],
                     "arm": name, "prompt": TASK[row["id"]], "text": text, "words": len(text.split()), "seed": seed,
                     "stop_reason": stop, "variant": VARIANT})
    d = OUT / name
    d.mkdir(exist_ok=True)
    (d / "drafts.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


write_condition("control_T0", [(CONTROL[f"{PID[j]}|seed{JOBS[j][1]}"]["text"], CONTROL[f"{PID[j]}|seed{JOBS[j][1]}"].get("stop_reason")) for j in range(N)])
for cond in CONDITIONS:
    write_condition(f"logic_{cond}", [(ARTICLES[cond][j]["text"].strip(), ARTICLES[cond][j]["stop_reason"]) for j in range(N)])

outl = {cond: {f"{PID[j]}|seed{JOBS[j][1]}": {"sections": OUTLINES[cond][j], "rendered": render(OUTLINES[cond][j])} for j in range(N)} for cond in CONDITIONS}
(OUT / "outlines.json").write_text(json.dumps(outl, ensure_ascii=False, indent=1), encoding="utf-8")
trace = {"plans": {f"{PID[j]}|seed{JOBS[j][1]}": PLANS.get(j) for j in range(N)},
         "draft_outline": {f"{PID[j]}|seed{JOBS[j][1]}": DRAFT.get(j) for j in range(N)},
         "premise": {f"{PID[j]}|seed{JOBS[j][1]}": PREMISE.get(j) for j in range(N)},
         "chains": {c: {f"{PID[j]}|seed{JOBS[j][1]}": v for j, v in t.items()} for c, t in TRACE.items()},
         "related": {f"{PID[j]}|seed{JOBS[j][1]}": RELATED[j] for j in range(N)}, "fallbacks": FALLBACKS}
(OUT / "trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")

# cost per condition = the stages that condition needs (shared stages are generated once and counted for every condition that uses them)
by_kind = cost_summary()
STAGES = {"simple": ["simple_outline"], "draft": ["plan", "draft_outline"],
          "imitate": ["plan", "draft_outline", "premise", "imitate_nofb"],
          "logic": ["plan", "draft_outline", "premise", "imitate_logic", "critic", "refine_outline"]}
cost_cond = {}
for cond in CONDITIONS:
    tot = {"calls": 0, "prompt_tokens": 0, "new_tokens": 0, "seconds": 0.0}
    for k in STAGES[cond] + [f"write_{cond}"]:
        for f, v in by_kind.get(k, {}).items():
            tot[f] += v
    tot["seconds"] = round(tot["seconds"], 1)
    cost_cond[cond] = tot

stats = {}
for cond in CONDITIONS:
    secs = [OUTLINES[cond][j] for j in range(N)]
    words = [len(render(s, 10 ** 6).split()) for s in secs]
    stats[cond] = {"sections_mean": round(sum(len(s) for s in secs) / N, 2), "outline_words_mean": round(sum(words) / N, 1),
                   "points_per_section_mean": round(sum(len(x["points"]) for s in secs for x in s) / max(1, sum(len(s) for s in secs)), 2),
                   "article_words_mean": round(sum(len(ARTICLES[cond][j]["text"].split()) for j in range(N)) / N, 1),
                   "article_hit_token_cap": sum(ARTICLES[cond][j]["stop_reason"] == "length_cap" for j in range(N))}
print("outline and article statistics:")
for c, s in stats.items():
    print(f"  {c:8s}", s)
print("calls, tokens and seconds per condition (planner stages + writer):")
for c, v in cost_cond.items():
    print(f"  {c:8s} {v}")
print("fallbacks:", len(FALLBACKS), "(see trace.json)")
manifest = {
    "run": RUN, "variant": VARIANT, "method": "LOGIC (Liu et al., Findings of EMNLP 2025), adapted to Lemkin's blog posts; outline then write",
    "conditions": CONDITIONS, "k_related": K_RELATED, "m_feedback": M_FEEDBACK, "max_sections": MAX_SECTIONS, "seeds": SEEDS_USE,
    "n_drafts": N, "retrieval_sha256": RETRIEVAL_SHA256, "control_sha256": CONTROL_SHA256, "panel_sha256": PANEL_SHA256,
    "planner_premise_critic": "base model: checkpoint-250's weights with the adapter off (the paper's zero-shot Llama-3.1-8B-Instruct)",
    "writer": "checkpoint-250 (adapter on), Kevin's one-line prompt plus the outline",
    "decoding": {"planner_premise_critic": PLAN, "writer": GEN}, "batch_size": BATCH,
    "cost_by_stage": by_kind, "cost_by_condition": cost_cond, "outline_and_article_stats": stats, "fallbacks": len(FALLBACKS),
    "deviations": [
        "Wikipedia outlines -> heading outlines of the K_RELATED most similar train-owned Lemkin blogs (Contriever); the paper's related-entity URL list step is replaced by this retrieval.",
        "Flat outlines ('## section' and '- points') instead of three or four levels: Lemkin's posts are short and flat; the paper's Wikipedia format would push the writer toward an encyclopedic article.",
        "Planning prompt has no Taylor Hawkins example (Listing 1) and asks for 4-7 sections; the paper's outlines have 8-15.",
        "Premise modules are definition -> core claim, background -> situation, events -> examples, significance -> takeaway (opinion blog, not a factual entity).",
        "Critic feedback follows Listing 7 (three pieces in one call) and is applied one piece at a time as in Algorithm 1; the critic is the base model, as the paper's Llama-3.1-8B setting.",
        "Article writing is ours: the paper (Sec. 3.6) only sketches section-parallel writing. Here checkpoint-250 writes the whole post from Kevin's one-line prompt plus a compact outline; the outline makes the prompt longer than the one the adapter was trained on.",
        "Not run: the paper's Prometheus rubric (Interest, Organization, Relevance, Coverage, Logicality, Breadth, Depth) and heading soft recall; outline adherence is computed on the laptop from the saved outlines and drafts.",
        "Batched sampling: one random seed per batch, so outputs are not bit-identical to single-prompt runs.",
        "Parse failures fall back to the previous stage's text (see trace.json fallbacks); no fallback looks at scores."],
    "split_used": "validation panel titles only; related outlines come from train-owned blogs; no reference answers or scores reach any model",
    "metrics": None,
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("saved:", OUT)
''', "summary")

nb = {"cells": CELLS, "metadata": src["metadata"], "nbformat": 4, "nbformat_minor": 5}
out = HERE / "06_logic.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "with", len(CELLS), "cells | retrieval", RETR_SHA[:12], "| control", CTRL_SHA[:12])
