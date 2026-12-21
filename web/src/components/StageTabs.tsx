import { useEffect, useState } from "react";
import { Flex, Spinner, Tabs, Text } from "@radix-ui/themes";
import type { Passage } from "../api";
import { depthOf, describe } from "../activity";
import { type Flow, STEP_NOTE, type Step, type StepKey } from "../flow";
import { RankedList } from "./RankedList";

const TAB_LABEL: Partial<Record<StepKey, string>> = { retrieve: "Retrieve", agent: "Agent", pool: "Rerank", repair: "Repair", final: "Final" };
const STAGES: StepKey[] = ["retrieve", "agent", "pool", "repair", "final"];

type Props = {
  flow: Flow;
  /** performance.now() when the search was sent: drives the live times; a new value is a new search */
  startedAt: number;
  running: boolean;
  /** the list the previous search ended with: shown, dimmed, until this one has a list, so passages move across */
  stale?: Passage[];
  error?: string;
};

/** The pipeline as tabs from left to right over one animated list. The selection follows the latest stage with a
 * list until the user picks one. */
export function StageTabs({ flow, startedAt, running, stale, error }: Props) {
  const [picked, setPicked] = useState<StepKey | null>(null);
  const [, tick] = useState(0);
  useEffect(() => {
    setPicked(null);
  }, [startedAt]);
  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => tick((n) => n + 1), 100);
    return () => clearInterval(t);
  }, [running]);
  const now = (performance.now() - startedAt) / 1000;

  const latestDone = [...STAGES].reverse().find((k) => flow.steps[k].status === "done");
  // the plain search's first-stage list arrives first (~0.15 s): show it while nothing is done yet
  const value = picked ?? latestDone ?? (flow.steps.retrieve.ranked?.length ? "retrieve" : "agent");
  const step = flow.steps[value];
  // the agent's list grows with its searches (the hits of every round, first seen first) until it picks its own
  const live = value === "agent" && step.status !== "done" ? hitsSoFar(flow) : null;
  const list = step.ranked ?? live ?? [];
  const showStale = !list.length && !!stale?.length;

  // one line under the tabs: what is happening while it runs, then what the chosen stage found
  const line = error || running ? null : step.status === "done" ? summary(value, step, flow) : null;

  return (
    <Flex direction="column" gap="3">
      <Tabs.Root value={value} onValueChange={(v) => setPicked(v as StepKey)}>
        <Tabs.List size="1">
          {STAGES.map((k) => (
            <Tabs.Trigger key={k} value={k} disabled={flow.steps[k].status === "pending"} title={STEP_NOTE[k]}>
              <TabLabel step={flow.steps[k]} label={TAB_LABEL[k]!} now={now} />
            </Tabs.Trigger>
          ))}
          <span className="ml-auto self-center pr-1 text-[12px] text-[var(--gray-a10)] tabular-nums">
            {running ? `${now.toFixed(1)} s` : flow.elapsed !== undefined ? `${flow.elapsed.toFixed(1)} s total` : ""}
          </span>
        </Tabs.List>
      </Tabs.Root>
      {line !== null ? (
        <Text size="2" color="gray" key={`${value}-line`} className="mag-enter min-h-6 leading-6" truncate>
          {line}
        </Text>
      ) : (
        <NowLine flow={flow} running={running} error={error} />
      )}
      {value === "agent" && <AgentTurns flow={flow} />}
      <RankedList ranked={showStale ? stale! : list} stale={showStale} />
    </Flex>
  );
}

/** What is happening right now, in one line that changes as it happens. */
function NowLine({ flow, running, error }: { flow: Flow; running: boolean; error?: string }) {
  let text: string, live = running;
  const opening = flow.status?.match(/^opening index (.+)$/);
  if (error) [text, live] = [`Search failed: ${error}`, false];
  else if (!running) text = "Stopped";
  else if (flow.queued !== undefined)
    text = flow.queued ? `Queued, ${flow.queued} search${flow.queued === 1 ? "" : "es"} ahead` : "Waiting for the model (another search is using it)";
  else if (opening) text = `Opening index ${opening[1]} (about 30 s)`;
  else if (!flow.activity) text = flow.steps.agent.status === "pending" ? "Starting…" : "Working…";
  else {
    const a = flow.activity;
    const d = describe(a, depthOf(a, performance.now()));
    text = a.phase === "search" && a.query ? `Searching “${a.query}” · ${d}` : d;
  }
  return (
    <Flex align="center" gap="2" className="min-h-6">
      {live && <Spinner size="1" />}
      {/* two elements: the entrance and the sweep are separate animations */}
      <Text size="2" key={text} truncate className="mag-enter" color={error ? "red" : undefined}>
        <span className={live ? "mag-shimmer" : ""}>{text}</span>
      </Text>
    </Flex>
  );
}

function hitsSoFar(flow: Flow): Passage[] {
  const seen = new Set<string>(), out: Passage[] = [];
  for (const t of flow.turns) for (const hs of t.hits) for (const p of hs) if (!seen.has(p.id)) (seen.add(p.id), out.push(p));
  return out.slice(0, 30);
}

function seconds(step: Step, now: number): number | null {
  if (step.status === "done") return (step.to ?? 0) - (step.from ?? 0);
  if (step.status === "running") return Math.max(0, now - (step.from ?? 0));
  return null;
}

function TabLabel({ step, label, now }: { step: Step; label: string; now: number }) {
  const s = seconds(step, now);
  return (
    <Flex align="center" gap="2">
      {step.status === "running" && <Spinner size="1" />}
      {label}
      {s !== null && <span className="text-[var(--gray-a10)] tabular-nums">{s.toFixed(1)} s</span>}
    </Flex>
  );
}

function summary(k: StepKey, step: Step, flow: Flow): string {
  const n = step.ranked?.length ?? 0;
  if (k === "retrieve") return `Top ${n} from one search on the question, before any agent`;
  if (k === "agent") {
    const searches = flow.turns.reduce((s, t) => s + t.searches.length, 0);
    return `${searches} search${searches === 1 ? "" : "es"}, ${n} passages picked`;
  }
  if (k === "pool") return `Top ${n} after widening and rescoring`;
  if (k === "repair")
    return flow.repairQueries?.length ? `Searched again: ${flow.repairQueries.join("; ")}; top ${n} after repair` : `Chain complete, no missing step; top ${n}`;
  return `${n} passages in reasoning order`;
}

function AgentTurns({ flow }: { flow: Flow }) {
  const rows = flow.turns.flatMap((t) => t.searches.map((q, i) => ({ key: `${t.turn}-${i}`, turn: t.turn, first: i === 0, q, hits: t.hits[i] ?? [] })));
  if (!rows.length) return null;
  return (
    <div className="flex flex-col gap-1 border-l border-[var(--gray-a5)] pl-3">
      {rows.map((r) => (
        <Flex key={r.key} align="baseline" gap="2" className="mag-enter min-w-0">
          <span className="w-3 shrink-0 text-[12px] text-[var(--gray-a9)] tabular-nums">{r.first ? r.turn : ""}</span>
          <Text size="2" weight="medium" className="shrink-0">
            {r.q}
          </Text>
          {r.hits.length > 0 && (
            <Text size="2" color="gray" truncate>
              → {r.hits.slice(0, 3).map((p) => p.title || p.id).join(" · ")}
            </Text>
          )}
        </Flex>
      ))}
    </div>
  );
}

/** The list a finished or stopped search shows (for the next search to start from). */
export function lastList(flow: Flow): Passage[] {
  const k = [...STAGES].reverse().find((s) => flow.steps[s].ranked?.length);
  return k ? flow.steps[k].ranked! : hitsSoFar(flow);
}
