// The search pipeline as a sequence of steps, built from the stream of events (package/API.md).
import type { Passage, SearchEvent } from "./api";

export type StepKey = "retrieve" | "agent" | "pool" | "repair" | "final" | "answer";

export type Step = {
  status: "pending" | "running" | "done";
  /** seconds since the search started, when the step started / ended (server clock) */
  from?: number;
  to?: number;
  /** the ranking this step produced */
  ranked?: Passage[];
};

export type AgentTurn = { turn: number; searches: string[]; hits: Passage[][] };

export type Flow = {
  /** the latest live activity, stamped with performance.now() when it arrived (none once the search is done) */
  activity?: { phase: string; query?: string; timing?: Record<string, number> | null; at: number } | null;
  queued?: number;
  status?: string;
  steps: Record<StepKey, Step>;
  turns: AgentTurn[];
  repairQueries?: string[];
  elapsed?: number;
};

export const SEARCH_STEPS: StepKey[] = ["retrieve", "agent", "pool", "repair", "final"];
export const CHAT_STEPS: StepKey[] = [...SEARCH_STEPS, "answer"];

export const STEP_LABEL: Record<StepKey, string> = {
  retrieve: "Retrieve",
  agent: "Search agent",
  pool: "Expand and rerank",
  repair: "Fill missing reasoning steps",
  final: "Order by the reasoning chain",
  answer: "Answer from the evidence",
};

export const STEP_NOTE: Record<StepKey, string> = {
  retrieve: "One search on the question itself, no agent: BM25 + layer-4 vectors first, then the 12-layer prefilter and the full judge",
  agent: "The model decides what to search, round after round, until every hop has evidence",
  pool: "Widen the candidates to a larger pool, judge each passage as evidence and rescore",
  repair: "Check the chain for a missing hop; if one is missing, write a new query and search again",
  final: "Walk the chain hop by hop, picking the next passage, for the final order",
  answer: "The same base model (without the retrieval LoRA) writes the answer from the evidence",
};

export function emptyFlow(): Flow {
  const steps = Object.fromEntries(CHAT_STEPS.map((k) => [k, { status: "pending" }])) as Record<StepKey, Step>;
  return { steps, turns: [] };
}

const NEXT: Partial<Record<StepKey, StepKey>> = { agent: "pool", pool: "repair", repair: "final", final: "answer" };

/** The flow after one more event (pure). */
export function applyEvent(f: Flow, e: SearchEvent): Flow {
  const steps = { ...f.steps };
  const set = (k: StepKey, s: Partial<Step>) => (steps[k] = { ...steps[k], ...s });
  switch (e.type) {
    case "queued":
      return { ...f, queued: e.position };
    case "status":
      return { ...f, status: e.message };
    case "start":
      set("agent", { status: "running", from: 0 });
      set("retrieve", { status: "running", from: 0 });
      return { ...f, queued: undefined, status: undefined, steps };
    case "turn":
      return { ...f, turns: [...f.turns, { turn: e.turn, searches: e.searches, hits: e.hits ?? [] }] };
    case "ranking": {
      // the plain search on the question: the first stage's list, then the judged one
      if (e.stage === "retrieve") {
        set("retrieve", { ranked: e.ranked });
        return { ...f, steps };
      }
      if (e.stage === "base") {
        set("retrieve", { status: "done", to: e.elapsed, ranked: e.ranked });
        return { ...f, steps };
      }
      const k = e.stage as StepKey;
      set(k, { status: "done", to: e.elapsed, ranked: e.ranked });
      const next = NEXT[k];
      if (next && next !== "answer") set(next, { status: "running", from: e.elapsed });
      return { ...f, steps, repairQueries: e.stage === "repair" ? (e.queries ?? []) : f.repairQueries };
    }
    case "evidence": // chat: the search is over, the answer starts
      set("answer", { status: "running", from: e.elapsed });
      return { ...f, steps, activity: { phase: "answer", at: performance.now() } };
    case "route": // chat: the base model has read the question; a reply without documents is written next
      return e.action === "search" ? f : { ...f, activity: { phase: "answer", at: performance.now() } };
    case "activity":
      return { ...f, activity: { phase: e.phase, query: e.query, timing: e.timing, at: performance.now() } };
    case "done":
      if (steps.answer.status === "running") set("answer", { status: "done", to: e.elapsed });
      if (steps.retrieve.status === "running") set("retrieve", { status: "done", to: e.elapsed }); // no plain search (chat)
      return { ...f, steps, elapsed: e.elapsed, activity: null };
    case "error":
      return { ...f, activity: null };
    default:
      return f;
  }
}
