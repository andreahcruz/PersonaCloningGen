import type { PersonaId } from "./prefs";
import type { SourceType } from "./types";

export interface PersonaConfig {
  id: PersonaId;
  name: string;
  initials: string;
  tagline: string;
  /** "write" drafts content in the persona's voice. "ask" answers questions from sources only. */
  mode: "write" | "ask";
  modeLabel: string;
  /** What the knowledge base for this persona is made of. */
  corpus: string;
  sourceTypes: SourceType[];
  heroTitle: string;
  heroBody: string;
  cta: string;
  /** Honest status line for the live backend. */
  liveNote: string;
}

export const PERSONAS: Record<PersonaId, PersonaConfig> = {
  lemkin: {
    id: "lemkin",
    name: "Jason Lemkin",
    initials: "JL",
    tagline: "SaaS operator voice",
    mode: "write",
    modeLabel: "Writes drafts",
    corpus: "Blog, LinkedIn, X and YouTube writing",
    sourceTypes: ["blog", "linkedin", "x", "youtube"],
    heroTitle: "Write in the voice of a SaaS operator",
    heroBody:
      "Retrieve passages from Jason Lemkin's real writing and generate LinkedIn posts, blogs, X threads and YouTube scripts with RAG and QLoRA fine-tuning.",
    cta: "Start writing",
    liveNote: "Connected to the generation backend.",
  },
  musk: {
    id: "musk",
    name: "Elon Musk",
    initials: "EM",
    tagline: "Interview simulation",
    mode: "ask",
    modeLabel: "Interview in his voice",
    corpus: "Public tweets and long-form interview transcripts",
    sourceTypes: ["x", "interview"],
    heroTitle: "Interview Elon Musk",
    heroBody:
      "Ask him anything and he answers in his own way of talking, from a model trained on his real public tweets and interview transcripts. It is an AI simulation, and every answer shows real passages on the same topic.",
    cta: "Start the interview",
    liveNote:
      "Connected to the interview service (POST /ask): the trained Musk model when the GPU model server is on, otherwise a base model answering from retrieved passages. Answers are an AI simulation, not his actual words.",
  },
};

export const PERSONA_LIST: PersonaConfig[] = [PERSONAS.lemkin, PERSONAS.musk];
