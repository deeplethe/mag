import { type ReactNode, useEffect, useRef, useState } from "react";
import type { Activity } from "../activity";
import { MagnifyingGlassIcon } from "@radix-ui/react-icons";
import { Card, Flex, Select, Spinner, Text, TextField } from "@radix-ui/themes";
import { type IndexInfo, type Passage, listIndexes, search } from "../api";
import { StageTabs, lastList } from "../components/StageTabs";
import { type Flow, applyEvent, emptyFlow } from "../flow";
import { EXAMPLES, KEYS, useStored } from "../settings";

type Run = {
  question: string;
  state: "running" | "done" | "error";
  startedAt: number;
  flow: Flow;
  elapsed?: number;
  error?: string;
};

const K_CHOICES = [5, 10, 20, 30];
/** the whole pipeline starts on its own this long after the last keystroke (Enter starts it at once) */
const AUTO_MS = 900, AUTO_MIN = 4;

export function SearchPage({ switcher, onActivity }: { switcher?: ReactNode; onActivity?: (a: Activity) => void }) {
  const [question, setQuestion] = useState("");
  const [run, setRun] = useState<Run | null>(null);
  const [indexes, setIndexes] = useState<IndexInfo[]>([]);
  const [indexName, setIndexName] = useStored<string>(KEYS.index, "");
  const [k, setK] = useStored<number>(KEYS.k, 10);
  const abort = useRef<AbortController | null>(null);
  const runRef = useRef<Run | null>(null); // the latest run, for a submit started from a timer
  runRef.current = run;

  useEffect(() => {
    listIndexes()
      .then(setIndexes)
      .catch(() => setIndexes([]));
  }, []);
  // the stored choice if the server still has it, else the index the engine has open
  const index = indexes.find((x) => x.name === indexName) ?? indexes.find((x) => x.active) ?? indexes[0];
  const running = run?.state === "running";
  const activity = running ? (run?.flow.activity ?? null) : null;
  useEffect(() => {
    onActivity?.(activity);
  }, [activity, onActivity]);

  // typing runs the whole pipeline: a pause starts it, a new pause stops the old one and starts again (the server
  // stops an abandoned search at its next step)
  const typed = question.trim();
  const composing = useRef(false); // an IME is still composing (pinyin is not the question yet)
  const [composed, setComposed] = useState(0);
  useEffect(() => {
    // a Chinese / Japanese character says about as much as two letters: "死亡" is a question, "ab" is not
    const size = [...typed].reduce((n, c) => n + (/[\u3040-\u9fff\uac00-\ud7af]/.test(c) ? 2 : 1), 0);
    if (composing.current || size < AUTO_MIN || typed === runRef.current?.question) return;
    const t = setTimeout(() => submit(typed), AUTO_MS);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [typed, composed]);
  // the list the last search got to: the next one starts from it, so passages that stay can be seen moving
  const [stale, setStale] = useState<Passage[]>([]);

  async function submit(q: string, opts: { k?: number; index?: string } = {}) {
    q = q.trim();
    if (!q) return;
    abort.current?.abort();
    if (runRef.current) setStale(lastList(runRef.current.flow));
    const ctrl = new AbortController();
    abort.current = ctrl;
    setQuestion(q);
    const update = (f: (r: Run) => Run) => setRun((r) => (r && !ctrl.signal.aborted ? f(r) : r));
    setRun({ question: q, state: "running", startedAt: performance.now(), flow: emptyFlow() });
    try {
      for await (const e of search(q, { k: opts.k ?? k, index: opts.index ?? index?.name }, ctrl.signal)) {
        update((r) => {
          const next = { ...r, flow: applyEvent(r.flow, e) };
          if (e.type === "done") return { ...next, state: "done", elapsed: e.elapsed };
          if (e.type === "error") return { ...next, state: "error", error: e.message };
          return next;
        });
      }
    } catch (err) {
      if (!ctrl.signal.aborted) update((r) => ({ ...r, state: "error", error: err instanceof Error ? err.message : String(err) }));
    }
    update((r) => (r.state === "running" ? { ...r, state: "error", error: "the connection closed early" } : r));
    // the engine may have switched to another index: refresh which one is open
    listIndexes()
      .then(setIndexes)
      .catch(() => {});
  }

  return (
      <Flex direction="column" gap="5" className="mx-auto w-full min-w-0 max-w-[760px] px-5 py-8 lg:mx-0 lg:pr-10 lg:pl-4">
        {switcher}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (!(running && question.trim() === run?.question)) submit(question);
          }}
        >
          <Flex gap="2">
            <TextField.Root
              className="flex-1"
              size="3"
              placeholder="Ask a question"
              aria-label="Question"
              value={question}
              onChange={(e) => {
                setQuestion(e.target.value);
                if (!e.target.value.trim()) {
                  abort.current?.abort();
                  setRun(null);
                }
              }}
              onCompositionStart={() => (composing.current = true)}
              onCompositionEnd={() => {
                composing.current = false;
                setComposed((n) => n + 1);
              }}
            >
              <TextField.Slot>
                <MagnifyingGlassIcon height="16" width="16" />
              </TextField.Slot>
              <TextField.Slot>{running && <Spinner size="2" />}</TextField.Slot>
            </TextField.Root>
          </Flex>
        </form>
        <Flex align="center" gap="4" wrap="wrap" mt="-2">
          <Flex align="center" gap="2">
            <Text size="1" color="gray">
              Return
            </Text>
            <Select.Root
              size="1"
              value={String(k)}
              onValueChange={(v) => {
                setK(Number(v));
                if (run) submit(run.question, { k: Number(v) });
              }}
            >
              <Select.Trigger variant="soft" color="gray" aria-label="Passages to return" />
              <Select.Content>
                {K_CHOICES.map((n) => (
                  <Select.Item key={n} value={String(n)}>
                    {n} passages
                  </Select.Item>
                ))}
              </Select.Content>
            </Select.Root>
          </Flex>
          {index && (
            <Flex align="center" gap="2">
              <Text size="1" color="gray">
                Index
              </Text>
              <Select.Root
                size="1"
                value={index.name}
                onValueChange={(v) => {
                  setIndexName(v);
                  if (run) submit(run.question, { index: v });
                }}
              >
                <Select.Trigger variant="soft" color="gray" aria-label="Index" />
                <Select.Content>
                  {indexes.map((x) => (
                    <Select.Item key={x.name} value={x.name}>
                      {x.name} · {x.passages.toLocaleString()} passages{x.active ? "" : " (about 30 s to open)"}
                    </Select.Item>
                  ))}
                </Select.Content>
              </Select.Root>
            </Flex>
          )}
        </Flex>

        {!run && <Examples onPick={(q) => submit(q)} />}

        {run && <StageTabs flow={run.flow} startedAt={run.startedAt} running={running} stale={stale} error={run.state === "error" ? run.error : undefined} />}
      </Flex>
  );
}

function Examples({ onPick }: { onPick: (q: string) => void }) {
  return (
    <Flex direction="column" gap="2" mt="4">
      <Text size="2" color="gray">
        Try these multi-hop questions:
      </Text>
      {EXAMPLES.map((q) => (
        <Card key={q} asChild>
          <button type="button" onClick={() => onPick(q)} className="cursor-pointer text-left">
            <Text size="2">{q}</Text>
          </button>
        </Card>
      ))}
    </Flex>
  );
}
