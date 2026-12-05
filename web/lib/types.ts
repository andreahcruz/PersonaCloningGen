export type FormatId =
  | "linkedin_post"
  | "blog_draft"
  | "x_thread"
  | "youtube_script";

export interface FormatOption {
  id: FormatId;
  label: string;
  blurb: string;
}

// The ids match the keys in formats/format_specs.yaml on the backend.
export const FORMATS: FormatOption[] = [
  { id: "linkedin_post", label: "LinkedIn post", blurb: "Short, punchy, one idea" },
  { id: "blog_draft", label: "Blog article", blurb: "Long form with sections" },
  { id: "x_thread", label: "X / Twitter thread", blurb: "Numbered, tweet-sized" },
  { id: "youtube_script", label: "YouTube script", blurb: "Spoken, with hooks" },
];

export type SourceType = "blog" | "linkedin" | "x" | "youtube" | "interview" | "unknown";
export type GenerationMethod = "baseline" | "personarag" | "qlora" | "model_f" | "ontology_rag" | "pass2" | "dpo_step735";

export interface OptionalModelStatus {
  configured: boolean;
  available: boolean;
  detail: string;
  adapters?: string[];
}

/** Readiness of the optional LightRAG + Relabel deployment path. */
export interface ModelFStatus {
  enabled: boolean;
  available: boolean;
  detail: string;
  snapshot_documents?: number;
  embedding_dimension?: number;
}

/** Readiness of the separately deployed experimental ontology pilot. */
export interface OntologyStatus {
  enabled: boolean;
  available: boolean;
  state: "disabled" | "ready" | "unavailable";
  detail: string;
  eligible_claims?: number;
  collection?: string;
  documents?: number;
}

export interface PersonaProfile {
  name: string;
  source: string;
  summary: string;
  /** True only for the clearly labelled sample profile used in mock mode. */
  mock: boolean;
}

export interface Source {
  id: string;
  text: string;
  /** Similarity in 0..1, or null when the backend does not report one. */
  score: number | null;
  sourceType: SourceType;
  title?: string;
  url?: string;
  date?: string;
  assertionId?: string;
  claim?: string;
  supportType?: "passage" | "document";
  retrievalRank?: number;
  validationOrigin?: "human" | "automated";
  sourceAuthorStatus?: "human_admitted" | "dataset_attributed_unverified";
  calibrationId?: string;
}

export interface GenerateRequest {
  format: FormatId;
  topic: string;
  audience: string;
  goal: string;
  cta: string;
  k: number;
  method: GenerationMethod;
  model?: string;
  temperature?: number;
}

/**
 * Measurements returned for one finished request. They are operational
 * signals, not a score of factuality, writing quality, or persona voice.
 */
export interface DraftMetrics {
  wordCount: number;
  characterCount: number;
  sentenceCount: number;
  sourceCount: number;
  sourceTypes: SourceType[];
  scope: "operational";
}

export type DraftCheckStatus = "pass" | "warn" | "fail" | "na";

/** A transparent rule-based diagnostic, not a model-judged quality score. */
export interface DraftCheck {
  status: DraftCheckStatus;
  detail: string;
  value: number | null;
}

export interface DraftChecks {
  completion: DraftCheck;
  formatCompliance: DraftCheck;
  promptEcho: DraftCheck;
  unsupportedNumbers: DraftCheck;
  sourceCopying: DraftCheck;
  scope: "deterministic";
}

export interface GenerateResult {
  content: string;
  sources: Source[];
  model: string;
  /** Server-reported latency, else measured in the browser. */
  latencyMs: number | null;
  requestId?: string;
  method: GenerationMethod;
  metrics: DraftMetrics;
  checks: DraftChecks;
  status: "complete" | "insufficient_evidence" | "draft_withheld";
  finishReason?: string | null;
  evidencePack?: {
    status: "complete" | "insufficient_evidence";
    collection?: string;
    documents?: number;
    retrieval_latency_ms?: number;
    topic_relevance?: Record<string, { verdict: "relevant" | "irrelevant" | "uncertain"; reason: string }> | null;
    topic_relevance_screen?: { version: string; model: string; prompt_sha256: string };
    exclusions?: Array<{ assertion_id: string; reason: string }>;
    document_expansions?: Array<{ assertion_id: string; source_url?: string; support_quote: string; retrieval_rank: number; support_type: "document"; writer_eligible: false }>;
    release_id?: string;
    claims?: Array<{ assertion_id: string; claim: string; support_quote: string; support_type: string; source_url?: string; retrieval_rank: number; validation_origin?: "human" | "automated"; validation_scope?: string; source_author_status?: "human_admitted" | "dataset_attributed_unverified"; structured_claim?: { predicate?: string; subject?: string; object?: string; conditions?: string[]; time?: string | null } }>;
  };
  /** True when the data is sample data, not real model output. */
  mock: boolean;
}

export interface ModelInfo {
  name: string;
  kind: "fine-tuned" | "base" | "embedding";
  available: boolean;
}

export type ServiceState = "ok" | "degraded" | "down" | "unknown";

export interface ServiceStatus {
  name: string;
  status: ServiceState;
  detail?: string;
}

export interface Statistics {
  totalDocuments: number;
  searchableChunks: number;
  trainingExamples: number;
  bySource?: Partial<Record<SourceType, number>>;
}

export interface EvaluationMetric {
  label: string;
  value: string;
  detail: string;
}

export interface EvaluationSource {
  branch: string;
  commit: string;
  report_url: string;
}

export interface EvaluationComparison {
  label: string;
  columns: string[];
  rows: string[][];
}

export interface EvaluationGroup {
  id: string;
  title: string;
  scope: string;
  summary: string;
  sample_size: string;
  source: EvaluationSource;
  metrics: EvaluationMetric[];
  limitations: string[];
  comparison?: EvaluationComparison;
}

export interface EvaluationData {
  version: string;
  title: string;
  description: string;
  groups: EvaluationGroup[];
}

export interface GrammarCheckRequest {
  text: string;
}

export interface GrammarIssue {
  message: string;
  matched_text: string;
  offset: number;
  length: number;
  rule_id: string;
  replacements: string[];
}

export interface GrammarCheckResult {
  word_count: number;
  issue_count: number;
  issues_per_100_words: number;
  issues: GrammarIssue[];
}

/** Separate source-grounded interview mode; it does not replace Lemkin generation. */
export type ElonMethod = "sft" | "base" | "rag";
export interface AskRequest {
  persona: "elon_musk";
  question: string;
  k: number;
  style?: "interview" | "report";
  method?: ElonMethod;
}
export interface ElonOptions {
  sft: boolean;
  base: boolean;
  rag: boolean;
  default: ElonMethod;
}
export interface AskResult {
  answer: string;
  sources: Source[];
  model: string;
  latencyMs: number | null;
  style: "interview" | "report";
  answerSource: "trained_model" | "retrieval_prompt" | "base_model" | "declined";
  method: ElonMethod;
  mock: boolean;
}

export interface HistoryItem {
  id: string;
  at: string;
  format: FormatId;
  topic: string;
  model: string;
  latencyMs: number | null;
  mock: boolean;
}
