// Client for the search API (package/API.md): POST /api/search answers with Server-Sent Events.

/** source: the file a file-library passage came from; page / image: a PDF passage's page (1-based) and its rendered page */
export type Passage = { id: string; title: string; text: string; score?: number; source?: string; page?: number; image?: string };

/** retrieve / base: the plain search on the question (its first stage, then judged), beside the agent */
export type Stage = "retrieve" | "base" | "agent" | "pool" | "repair" | "final";

export type SearchEvent =
  | { type: "queued"; position: number }
  | { type: "status"; message: string }
  | { type: "start"; id: string; question: string; index: string; created: number; search_question?: string }
  | { type: "turn"; turn: number; searches: string[]; reads: string[]; chain: string[]; pending: string[]; hits?: Passage[][]; done: boolean; elapsed: number }
  | { type: "ranking"; stage: Stage; elapsed: number; ranked: Passage[]; queries?: string[] }
  | { type: "done"; elapsed: number; stages: Record<string, number>; ranked: Passage[]; answer?: string; action?: ChatAction; unrelated?: boolean }
  // chat only: what this turn needs (a new search, the previous turn's evidence, or no documents)
  | { type: "route"; action: ChatAction; question: string }
  // chat only: the search's own "done" is sent as "evidence", then the answer arrives in pieces
  | { type: "evidence"; elapsed: number; stages: Record<string, number>; ranked: Passage[]; unrelated?: boolean }
  | { type: "answer"; delta: string }
  // live: which part of the model is working (generate / search / search_done / pool / repair / select)
  | { type: "activity"; phase: string; query?: string; timing?: Record<string, number> | null }
  | { type: "error"; message: string };

export type SearchOptions = {
  /** passages returned, 1-30 (server default 10) */
  k?: number;
  /** index name (server default: the open one; another one takes ~20 s to open) */
  index?: string;
};

export type IndexInfo = { name: string; passages: number; active: boolean };

export async function listIndexes(): Promise<IndexInfo[]> {
  const r = await fetch("/api/indexes");
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return (await r.json()).indexes;
}

export type QuickResult = { index: string; query?: string; ranked: Passage[]; elapsed?: number; switching?: boolean };

/** The first stage alone (BM25 + 4-layer vectors) on the open index: results while the user types. */
export async function quick(q: string, k = 10, signal?: AbortSignal): Promise<QuickResult> {
  const r = await fetch(`/api/quick?q=${encodeURIComponent(q)}&k=${k}`, { signal });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export type ChatAction = "search" | "reuse" | "chat";

/** evidence: on an assistant message, the passages its answer used (a follow-up may reuse them) */
export type ChatMessage = { role: "user" | "assistant"; content: string; evidence?: Passage[] };

/** Runs one search; yields every event as it arrives. Throws on HTTP or network errors. */
export function search(question: string, opts: SearchOptions = {}, signal?: AbortSignal): AsyncGenerator<SearchEvent> {
  return stream("/api/search", { question, ...opts }, signal);
}

/** One chat turn (messages end with the user's): the search's events, then the answer in pieces, then "done". */
export function chat(messages: ChatMessage[], opts: SearchOptions = {}, signal?: AbortSignal): AsyncGenerator<SearchEvent> {
  return stream("/api/chat", { messages, ...opts }, signal);
}

async function* stream(path: string, body: unknown, signal?: AbortSignal): AsyncGenerator<SearchEvent> {
  const resp = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!resp.ok || !resp.body) {
    const msg = await resp.json().then((j) => j.error as string).catch(() => resp.statusText);
    throw new Error(msg || `HTTP ${resp.status}`);
  }
  const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let cut: number;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      const data = block
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trimStart())
        .join("\n");
      if (data) yield JSON.parse(data) as SearchEvent;
    }
  }
}
