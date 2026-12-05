import { API_BASE, IS_MOCK } from "./config";
import {
  EVALUATION,
  MOCK_HEALTH,
  MOCK_MODELS,
  MOCK_PERSONA,
  MOCK_STATS,
  mockGrammarCheck,
  mockAsk,
  mockGenerate,
  mockSearch,
} from "./mock";
import type {
  EvaluationData,
  AskRequest,
  AskResult,
  ElonOptions,
  DraftMetrics,
  DraftChecks,
  FormatId,
  GenerateRequest,
  GenerateResult,
  GenerationMethod,
  GrammarCheckResult,
  ModelInfo,
  ModelFStatus,
  OptionalModelStatus,
  OntologyStatus,
  PersonaProfile,
  ServiceStatus,
  Source,
  SourceType,
  Statistics,
} from "./types";
import { FORMATS } from "./types";

// Every page talks to the backend only through this file. See docs/FRONTEND_API_CONTRACT.md for
// the endpoints. "Exists" means the backend on QLoRAFT has it today; "Proposed" means we still
// need it from the backend owners.

export class ApiError extends Error {
  status: number;
  hint?: string;
  constructor(message: string, status = 0, hint?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.hint = hint;
  }
}

/** Thrown for endpoints the backend does not have yet, so pages can show an empty state. */
export class NotAvailableError extends ApiError {
  constructor(endpoint: string) {
    super(
      `The backend does not provide ${endpoint} yet.`,
      404,
      "See docs/FRONTEND_API_CONTRACT.md for what the frontend expects.",
    );
    this.name = "NotAvailableError";
  }
}

const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch {
    throw new ApiError(
      "Could not reach the backend.",
      0,
      "Check that the backend is running and NEXT_PUBLIC_API_BASE points at it.",
    );
  }
  if (!res.ok) {
    if (res.status === 404) throw new NotAvailableError(path);
    let detail = `Request failed (${res.status})`;
    let hint: string | undefined;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
      if (typeof body?.hint === "string") hint = body.hint;
    } catch {
      /* body was not JSON */
    }
    throw new ApiError(detail, res.status, hint);
  }
  return (await res.json()) as T;
}

// ---- Formats (exists: GET /formats -> string[]) ----
export async function getFormats(): Promise<FormatId[]> {
  if (IS_MOCK) return FORMATS.map((f) => f.id);
  const ids = await request<string[]>("/formats");
  const known = new Set<string>(FORMATS.map((f) => f.id));
  return ids.filter((i): i is FormatId => known.has(i));
}

// ---- Persona (GET /persona -> { name, source, summary }) ----
export async function getPersona(): Promise<PersonaProfile> {
  if (IS_MOCK) return MOCK_PERSONA;
  const body = await request<Omit<PersonaProfile, "mock">>("/persona");
  return { ...body, mock: false };
}

// ---- Models (proposed: GET /models) ----
export async function getModels(): Promise<{ models: ModelInfo[]; fromBackend: boolean }> {
  if (IS_MOCK) return { models: MOCK_MODELS, fromBackend: false };
  try {
    const body = await request<{ models: ModelInfo[] }>("/models");
    return { models: body.models, fromBackend: true };
  } catch (e) {
    if (e instanceof NotAvailableError) {
      // Fall back to the two names the project uses so the picker still works.
      return {
        models: [
          { name: "lemkin-clone", kind: "fine-tuned", available: true },
          { name: "llama3.1", kind: "base", available: true },
        ],
        fromBackend: false,
      };
    }
    throw e;
  }
}

// ---- Model F status (GET /model-f/status) ----
// A missing route means this is an older deployment, not an app-wide failure.
export async function getModelFStatus(): Promise<ModelFStatus> {
  if (IS_MOCK) {
    return {
      enabled: false,
      available: false,
      detail: "Model F is unavailable in mock mode.",
    };
  }
  try {
    return await request<ModelFStatus>("/model-f/status");
  } catch (error) {
    if (error instanceof NotAvailableError) {
      return {
        enabled: false,
        available: false,
        detail: "This deployment does not include Model F.",
      };
    }
    return {
      enabled: false,
      available: false,
      detail: "Model F status is unavailable.",
    };
  }
}

// ---- Ontology RAG status (GET /health/ontology) ----
export async function getOntologyStatus(): Promise<OntologyStatus> {
  if (IS_MOCK) {
    return {
      enabled: true,
      available: true,
      state: "ready",
      detail: "Sample reviewed ontology evidence is available in mock mode.",
      eligible_claims: 1,
      collection: "lemkin_train_only_v2_shadow",
      documents: 21193,
    };
  }
  try {
    return await request<OntologyStatus>("/ontology/status");
  } catch (error) {
    return {
      enabled: false,
      available: false,
      state: "unavailable",
      detail: error instanceof ApiError ? error.message : "Ontology RAG status is unavailable.",
    };
  }
}

/** An unavailable optional adapter must never disable the other methods. */
export async function getOptionalModelStatus(kind: "model-server" | "dpo-step735"): Promise<OptionalModelStatus> {
  if (IS_MOCK) return { configured: false, available: false, detail: "Not available in mock mode." };
  try {
    return await request<OptionalModelStatus>(`/${kind}/status`);
  } catch (error) {
    return { configured: false, available: false, detail: error instanceof ApiError ? error.message : "Status unavailable." };
  }
}

export async function getElonOptions(): Promise<ElonOptions> {
  const fallback: ElonOptions = { sft: false, base: false, rag: true, default: "rag" };
  if (IS_MOCK) return fallback;
  try { return await request<ElonOptions>("/ask/options"); } catch { return fallback; }
}

export async function askPersona(req: AskRequest): Promise<AskResult> {
  if (IS_MOCK) { await wait(600); return mockAsk(req); }
  const started = performance.now();
  const raw = await request<{
    answer?: string; sources?: RawSource[]; model?: string; latency_ms?: number;
    style?: string; answer_source?: string; method?: string;
  }>("/ask", { method: "POST", body: JSON.stringify(req) });
  if (!raw.answer?.trim()) throw new ApiError("The interview model returned an empty answer.", 502);
  return {
    answer: raw.answer,
    sources: (raw.sources ?? []).map(mapSource),
    model: raw.model ?? "unknown",
    latencyMs: raw.latency_ms ?? Math.round(performance.now() - started),
    style: raw.style === "report" ? "report" : "interview",
    answerSource: raw.answer_source === "trained_model" || raw.answer_source === "base_model" || raw.answer_source === "declined"
      ? raw.answer_source : "retrieval_prompt",
    method: raw.method === "sft" || raw.method === "base" ? raw.method : "rag",
    mock: false,
  };
}

// ---- Generate (exists: POST /generate -> { draft }; target adds sources, model, latency) ----
interface RawSource {
  id?: string;
  text?: string;
  score?: number | null;
  source_type?: string;
  title?: string;
  url?: string;
  date?: string;
  assertion_id?: string;
  claim?: string;
  support_type?: "passage" | "document";
  retrieval_rank?: number;
  validation_origin?: "human" | "automated";
  source_author_status?: "human_admitted" | "dataset_attributed_unverified";
  calibration_id?: string;
}

interface RawGenerate {
  draft?: string;
  content?: string;
  sources?: RawSource[];
  model?: string;
  latency_ms?: number;
  request_id?: string;
  method?: GenerationMethod;
  status?: "complete" | "insufficient_evidence" | "draft_withheld";
  evidence_pack?: GenerateResult["evidencePack"];
  finish_reason?: string | null;
  metrics?: {
    word_count?: number;
    character_count?: number;
    sentence_count?: number;
    source_count?: number;
    source_types?: string[];
    scope?: "operational";
  };
  checks?: {
    completion?: { status?: "pass" | "warn" | "fail" | "na"; detail?: string; value?: number | null };
    format_compliance?: { status?: "pass" | "warn" | "fail" | "na"; detail?: string; value?: number | null };
    prompt_echo?: { status?: "pass" | "warn" | "fail" | "na"; detail?: string; value?: number | null };
    unsupported_numbers?: { status?: "pass" | "warn" | "fail" | "na"; detail?: string; value?: number | null };
    source_copying?: { status?: "pass" | "warn" | "fail" | "na"; detail?: string; value?: number | null };
    scope?: "deterministic";
  };
}

const SOURCE_TYPES: SourceType[] = ["blog", "linkedin", "x", "youtube", "interview"];

function mapSource(s: RawSource, i: number): Source {
  const t = (s.source_type ?? "unknown").toLowerCase();
  return {
    id: s.id ?? `src-${i}`,
    text: s.text ?? "",
    score: typeof s.score === "number" ? s.score : null,
    sourceType: (SOURCE_TYPES as string[]).includes(t) ? (t as SourceType) : "unknown",
    title: s.title,
    url: s.url,
    date: s.date,
    assertionId: s.assertion_id,
    claim: s.claim,
    supportType: s.support_type,
    retrievalRank: s.retrieval_rank,
    validationOrigin: s.validation_origin,
    sourceAuthorStatus: s.source_author_status,
    calibrationId: s.calibration_id,
  };
}

function unavailableChecks(): DraftChecks {
  const unavailable = { status: "na" as const, detail: "Not returned by this backend version.", value: null };
  return {
    completion: unavailable,
    formatCompliance: unavailable,
    promptEcho: unavailable,
    unsupportedNumbers: unavailable,
    sourceCopying: unavailable,
    scope: "deterministic",
  };
}

function mapChecks(raw: RawGenerate["checks"]): DraftChecks {
  if (!raw) return unavailableChecks();
  const map = (check: { status?: "pass" | "warn" | "fail" | "na"; detail?: string; value?: number | null } | undefined) => ({
    status: check?.status ?? "na" as const,
    detail: check?.detail ?? "Not returned by this backend version.",
    value: typeof check?.value === "number" ? check.value : null,
  });
  return {
    completion: map(raw.completion),
    formatCompliance: map(raw.format_compliance),
    promptEcho: map(raw.prompt_echo),
    unsupportedNumbers: map(raw.unsupported_numbers),
    sourceCopying: map(raw.source_copying),
    scope: raw.scope ?? "deterministic",
  };
}

export async function generate(req: GenerateRequest): Promise<GenerateResult> {
  if (IS_MOCK) {
    await wait(900);
    return mockGenerate(req);
  }
  const started = performance.now();
  const raw = await request<RawGenerate>("/generate", {
    method: "POST",
    body: JSON.stringify(req),
  });
  const status = raw.status ?? "complete";
  const content = raw.content ?? raw.draft ?? "";
  if (status === "complete" && !content.trim()) {
    throw new ApiError("The model returned an empty draft.", 502, "Try again or pick another model.");
  }
  const sources = (raw.sources ?? []).map(mapSource);
  const fallbackWords = content.trim().split(/\s+/).filter(Boolean).length;
  const rawTypes = raw.metrics?.source_types ?? sources.map((source) => source.sourceType);
  const sourceTypes = rawTypes.filter((type): type is SourceType => (SOURCE_TYPES as string[]).includes(type));
  const metrics: DraftMetrics = {
    wordCount: raw.metrics?.word_count ?? fallbackWords,
    characterCount: raw.metrics?.character_count ?? content.length,
    sentenceCount: raw.metrics?.sentence_count ?? (content.trim() ? 1 : 0),
    sourceCount: raw.metrics?.source_count ?? sources.length,
    sourceTypes,
    scope: raw.metrics?.scope ?? "operational",
  };
  return {
    content,
    sources,
    model: raw.model ?? req.model ?? "default",
    latencyMs: raw.latency_ms ?? Math.round(performance.now() - started),
    requestId: raw.request_id,
    method: raw.method ?? req.method,
    metrics,
    checks: mapChecks(raw.checks),
    status,
    evidencePack: raw.evidence_pack,
    finishReason: raw.finish_reason,
    mock: false,
  };
}

// ---- Sources (proposed: GET /sources?q=&type=&limit=) ----
export async function searchSources(query: string, type: string): Promise<Source[]> {
  if (IS_MOCK) {
    await wait(250);
    return mockSearch(query, type);
  }
  const params = new URLSearchParams({ q: query, type, limit: "30" });
  const body = await request<{ items: RawSource[] }>(`/sources?${params}`);
  return body.items.map(mapSource);
}

// ---- Statistics (proposed: GET /statistics) ----
export async function getStatistics(): Promise<Statistics> {
  if (IS_MOCK) return MOCK_STATS;
  const b = await request<{
    total_documents: number;
    searchable_chunks: number;
    training_examples: number;
  }>("/statistics");
  return {
    totalDocuments: b.total_documents,
    searchableChunks: b.searchable_chunks,
    trainingExamples: b.training_examples,
  };
}

// ---- Health (exists: GET /health -> { status }; proposed: GET /health/dependencies) ----
export async function getHealth(): Promise<{ services: ServiceStatus[]; detailed: boolean }> {
  if (IS_MOCK) return { services: MOCK_HEALTH, detailed: true };
  try {
    const body = await request<{ services: ServiceStatus[] }>("/health/dependencies");
    return { services: body.services, detailed: true };
  } catch (e) {
    if (!(e instanceof NotAvailableError)) throw e;
    // Only the basic check exists today.
    await request<{ status: string }>("/health");
    return { services: [{ name: "FastAPI", status: "ok" }], detailed: false };
  }
}

// ---- Evaluation (proposed: GET /evaluation) ----
export async function getEvaluation(): Promise<EvaluationData> {
  if (IS_MOCK) return EVALUATION;
  return request<EvaluationData>("/evaluation");
}

// ---- Optional grammar screening (POST /quality/grammar) ----
export async function checkGrammar(text: string): Promise<GrammarCheckResult> {
  if (IS_MOCK) return mockGrammarCheck(text);
  return request<GrammarCheckResult>("/quality/grammar", {
    method: "POST",
    body: JSON.stringify({ text }),
  });
}
