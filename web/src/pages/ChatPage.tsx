import { type ReactNode, useEffect, useRef, useState } from "react";
import { ExclamationTriangleIcon, FileTextIcon, PaperPlaneIcon, PlusIcon } from "@radix-ui/react-icons";
import { Badge, Box, Button, Callout, Card, Dialog, Flex, Popover, ScrollArea, Spinner, Text, TextField } from "@radix-ui/themes";
import type { Activity } from "../activity";
import { type ChatAction, type ChatMessage, type Passage, chat } from "../api";
import { Evidence } from "../components/Evidence";
import { type Flow, applyEvent, emptyFlow } from "../flow";
import { EXAMPLES, searchOptions } from "../settings";

type Turn = {
  id: number;
  question: string;
  state: "running" | "done" | "error";
  startedAt: number;
  flow: Flow;
  /** the standalone question the search used, when the model rewrote a follow-up */
  searchQuestion?: string;
  answer: string;
  evidence: Passage[];
  /** what the turn needed: a new search, the previous turn's evidence, or no documents */
  action?: ChatAction;
  /** the search judged none of the passages relevant */
  unrelated?: boolean;
  elapsed?: number;
  error?: string;
};


export function ChatPage({ switcher, onActivity }: { switcher?: ReactNode; onActivity?: (a: Activity) => void }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const abort = useRef<AbortController | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const running = turns.at(-1)?.state === "running";
  const activity = running ? (turns.at(-1)?.flow.activity ?? null) : null;
  useEffect(() => {
    onActivity?.(activity);
  }, [activity, onActivity]);

  // braces: scroll methods return a Promise in newer browsers, and an effect must not return anything but a cleanup
  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end", behavior: "smooth" });
  }, [turns.length]);

  async function send(text: string) {
    const q = text.trim();
    if (!q || running) return;
    const done = turns.filter((t) => t.state === "done");
    // the last answer carries its evidence, so a follow-up like "explain more" can reuse it without a new search
    const history: ChatMessage[] = done.flatMap((t, i) => [
      { role: "user" as const, content: t.question },
      { role: "assistant" as const, content: t.answer, ...(i === done.length - 1 && t.evidence.length ? { evidence: t.evidence.slice(0, 10) } : {}) },
    ]);
    const id = Date.now();
    const ctrl = new AbortController();
    abort.current = ctrl;
    setDraft("");
    setTurns((ts) => [...ts, { id, question: q, state: "running", startedAt: performance.now(), flow: emptyFlow(), answer: "", evidence: [] }]);
    const upd = (f: (t: Turn) => Turn) => setTurns((ts) => ts.map((t) => (t.id === id ? f(t) : t)));
    try {
      for await (const e of chat([...history, { role: "user", content: q }], searchOptions(), ctrl.signal)) {
        upd((t) => {
          const n = { ...t, flow: applyEvent(t.flow, e) };
          if (e.type === "route") return { ...n, action: e.action, searchQuestion: e.action === "search" && e.question !== q ? e.question : undefined };
          if (e.type === "evidence") return { ...n, evidence: e.ranked, unrelated: e.unrelated };
          if (e.type === "answer") return { ...n, answer: t.answer + e.delta };
          if (e.type === "done")
            return { ...n, state: "done", answer: e.answer ?? t.answer, evidence: e.ranked, elapsed: e.elapsed, unrelated: e.unrelated };
          if (e.type === "error") return { ...n, state: "error", error: e.message };
          return n;
        });
      }
    } catch (err) {
      if (!ctrl.signal.aborted) upd((t) => ({ ...t, state: "error", error: err instanceof Error ? err.message : String(err) }));
    }
  }

  function reset() {
    abort.current?.abort();
    setTurns([]);
  }

  return (
    <div className="mx-auto w-full min-w-0 max-w-[760px] px-5 pt-8 lg:mx-0 lg:pr-10 lg:pl-4">
      <Flex direction="column" gap="5" className="min-h-[calc(100vh-7rem)]">
        <Flex align="center" justify="between">
          {switcher}
          {turns.length > 0 && (
            <Button size="1" variant="soft" color="gray" onClick={reset}>
              <PlusIcon />
              New chat
            </Button>
          )}
        </Flex>

        {turns.length === 0 && (
          <Flex direction="column" gap="2" mt="4">
            <Text size="2" color="gray">
              When a question needs the library, MAG searches for evidence first, then the same base model (without the retrieval LoRA) answers from it. Follow-ups reuse the last evidence; small talk skips search. Try:
            </Text>
            {EXAMPLES.map((q) => (
              <Card key={q} asChild>
                <button type="button" onClick={() => send(q)} className="cursor-pointer text-left">
                  <Text size="2">{q}</Text>
                </button>
              </Card>
            ))}
          </Flex>
        )}

        <Flex direction="column" gap="6" className="flex-1">
          {turns.map((t) => (
            <TurnView key={t.id} turn={t} />
          ))}
          <div ref={bottom} />
        </Flex>

        <Box className="sticky bottom-0 bg-[var(--color-background)] pt-2 pb-6">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              send(draft);
            }}
          >
            <Flex gap="2">
              <TextField.Root
                className="flex-1"
                size="3"
                placeholder={turns.length ? "Ask a follow-up" : "Ask a question"}
                aria-label="Message"
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
              />
              <Button size="3" type="submit" loading={running} disabled={!draft.trim()}>
                <PaperPlaneIcon />
                Send
              </Button>
            </Flex>
          </form>
        </Box>
      </Flex>
    </div>
  );
}

/** One line saying what the search is doing now (chat shows no stage details). */
function progressText(f: Flow, answering: boolean, action?: ChatAction): string {
  const before = f.steps.agent.status === "pending";   // the search has not started yet
  if (f.queued !== undefined && before) return `Queued, ${f.queued} ahead`;
  const opening = f.status?.match(/^opening index (.+)$/);
  if (opening && before) return `Opening index ${opening[1]} (about 30 s)`;
  if (!action) return "Reading the question…";
  if (action === "chat") return "Replying…";
  if (action === "reuse") return "Answering from the last evidence…";
  if (answering) return "Answering…";
  if (f.steps.agent.status === "running") {
    const q = f.turns.at(-1)?.searches.at(-1);
    return q ? `Searching: ${q}` : "Searching…";
  }
  if (f.steps.final.status === "done") return "Answering…";
  return "Collecting evidence…";
}

function TurnView({ turn }: { turn: Turn }) {
  const waiting = turn.state === "running" && !turn.answer;
  return (
    <Flex direction="column" gap="3">
      <Flex justify="end">
        <Box className="max-w-[80%] rounded-[var(--radius-4)] bg-[var(--accent-a3)] px-4 py-2">
          <Text size="3">{turn.question}</Text>
        </Box>
      </Flex>

      {waiting && (
        <Flex align="center" gap="2">
          <Spinner size="1" />
          <Text size="2" color="gray" truncate>
            {progressText(turn.flow, turn.flow.steps.answer.status === "running", turn.action)}
          </Text>
        </Flex>
      )}
      {turn.action && turn.action !== "search" && (
        <Text size="1" color="gray">
          {turn.action === "reuse" ? "Reused the last evidence, no new search" : "No library needed, no search"}
        </Text>
      )}
      {turn.searchQuestion && (
        <Text size="1" color="gray">
          Searched: {turn.searchQuestion}
        </Text>
      )}
      {turn.answer && (
        <Text as="div" size="3" className="leading-relaxed whitespace-pre-wrap">
          {withCitations(turn.answer, turn.evidence.slice(0, 10))}
        </Text>
      )}
      {turn.state === "error" && (
        <Callout.Root color="red">
          <Callout.Icon>
            <ExclamationTriangleIcon />
          </Callout.Icon>
          <Callout.Text>Error: {turn.error}</Callout.Text>
        </Callout.Root>
      )}
      {turn.answer && turn.evidence.length > 0 && (
        <Dialog.Root>
          <Dialog.Trigger>
            <Button size="1" variant="ghost" color="gray" className="m-0 self-start">
              <FileTextIcon />
              Evidence · {turn.evidence.length} passages{turn.elapsed !== undefined ? ` · ${turn.elapsed.toFixed(1)} s` : ""}
            </Button>
          </Dialog.Trigger>
          <Dialog.Content maxWidth="760px">
            <Dialog.Title>Evidence</Dialog.Title>
            <Dialog.Description size="2" color="gray" mb="4">
              {turn.searchQuestion ?? turn.question}
            </Dialog.Description>
            <Flex direction="column" gap="3">
              {turn.evidence.map((p, i) => (
                <Evidence key={p.id} rank={i + 1} passage={p} />
              ))}
            </Flex>
            <Flex justify="end" mt="4">
              <Dialog.Close>
                <Button variant="soft" color="gray">
                  Close
                </Button>
              </Dialog.Close>
            </Flex>
          </Dialog.Content>
        </Dialog.Root>
      )}
    </Flex>
  );
}

/** The answer text with each [n] (n = an evidence number) as a citation that opens that passage beside it. */
function withCitations(text: string, evidence: Passage[]): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(/\[(\d+)\]/g)) {
    const n = Number(m[1]);
    if (n < 1 || n > evidence.length) continue;
    out.push(text.slice(last, m.index));
    out.push(<Citation key={m.index} n={n} passage={evidence[n - 1]} />);
    last = m.index! + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

function Citation({ n, passage }: { n: number; passage: Passage }) {
  return (
    <Popover.Root>
      <Popover.Trigger>
        <Badge asChild size="1" variant="soft" className="mx-0.5 cursor-pointer align-baseline">
          <button type="button" aria-label={`Evidence ${n}`}>
            {n}
          </button>
        </Badge>
      </Popover.Trigger>
      <Popover.Content size="2" maxWidth="480px" className="whitespace-normal">
        <Flex align="baseline" gap="2" wrap="wrap" mb="1">
          <Text size="1" color="gray" className="tabular-nums">
            [{n}]
          </Text>
          <Text size="3" weight="bold">
            {passage.title || "(untitled)"}
          </Text>
        </Flex>
        <ScrollArea type="auto" scrollbars="vertical" className="max-h-72">
          <Text as="p" size="2" className="pr-3 leading-relaxed">
            {passage.text}
          </Text>
        </ScrollArea>
      </Popover.Content>
    </Popover.Root>
  );
}
