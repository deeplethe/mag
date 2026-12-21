// Settings shared by the search and chat modes, kept in localStorage.
import { useState } from "react";
import type { SearchOptions } from "./api";

export const KEYS = { k: "mag-k", index: "mag-index", mode: "mag-mode" } as const;

export function useStored<T>(key: string, initial: T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => read(key, initial));
  return [v, (x: T) => (setV(x), localStorage.setItem(key, JSON.stringify(x)))];
}

function read<T>(key: string, initial: T): T {
  const raw = localStorage.getItem(key);
  if (raw === null) return initial;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return initial;
  }
}

/** The current passage count and index, as the search page last set them. */
export function searchOptions(): SearchOptions {
  const index = read<string>(KEYS.index, "");
  return { k: read<number>(KEYS.k, 10), ...(index ? { index } : {}) };
}

export const EXAMPLES = [
  "When does regular season start in the league where a team has played the most games in the competition where they give out the MLB MVP award after?",
  "When did the party that gained control of Congress in the midterm elections in 1946 take control of the government branch that determines the rules of the US House?",
];
