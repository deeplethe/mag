// What the model is doing right now, from the engine's live "activity" events (package/API.md). Shared by the
// status line and the model view (kept apart from the three.js code so the status line does not pull it in).
import type { Flow } from "./flow";

export type Activity = Flow["activity"];

// typical stage times of one search on a 4090 (tool-server timing, 12-13): first stage, then the 12-layer prefilter
const T_RETRIEVE = 0.14, T_PREFILTER = 0.45;

/** How deep the model is working `now` (performance.now()): 4, 12 or 32 layers, 0 when idle. */
export function depthOf(a: Activity, now: number): number {
  if (!a) return 0;
  if (a.phase === "search") {
    const dt = (now - a.at) / 1000;
    return dt < T_RETRIEVE ? 4 : dt < T_RETRIEVE + T_PREFILTER ? 12 : 32;
  }
  return 32;
}

/** One line on what that depth is doing. */
export function describe(a: Activity, depth: number): string {
  if (!a) return "Idle";
  switch (a.phase) {
    case "search":
      return depth === 4 ? "Retrieve: BM25 + layer-4 vectors, library → 100" : depth === 12 ? "Prefilter: 12 layers judge 100 → 30" : "Judge: 32 layers judge 30 → 10";
    case "search_done":
    case "generate":
      return "Agent: 32 layers write the next step";
    case "pool":
      return "Rerank: 32 layers score each passage";
    case "repair":
      return "Repair: 32 layers look for a missing hop";
    case "select":
      return "Order: 32 layers pick hop by hop";
    case "answer":
      return "Answer: the base model writes from the evidence";
    default:
      return "All 32 layers";
  }
}
