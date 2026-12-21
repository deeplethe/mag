import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import {
  CheckCircledIcon,
  CrossCircledIcon,
  DotsHorizontalIcon,
  DownloadIcon,
  FileIcon,
  FileTextIcon,
  ImageIcon,
  MoveIcon,
  Pencil1Icon,
  PlusIcon,
  TrashIcon,
  UploadIcon,
} from "@radix-ui/react-icons";
import {
  AlertDialog,
  Badge,
  Box,
  Button,
  Callout,
  Card,
  Checkbox,
  Container,
  Dialog,
  DropdownMenu,
  Flex,
  IconButton,
  Progress,
  Spinner,
  Table,
  Text,
  TextField,
  Tooltip,
} from "@radix-ui/themes";
import {
  type Entry,
  FileError,
  type IndexState,
  libraryStatus,
  type Pending,
  contentUrl,
  formatSize,
  formatTime,
  fromDrop,
  fromInput,
  joinPath,
  listDir,
  mkdir,
  move,
  remove,
  upload,
} from "../files";
import { linkTo, navigate } from "../router";

/** /files/a/b -> "a/b" */
function dirOf(pathname: string): string {
  return pathname
    .replace(/^\/files\/?/, "")
    .split("/")
    .filter(Boolean)
    .map(decodeURIComponent)
    .join("/");
}
const hrefOf = (dir: string) => "/files" + (dir ? "/" + dir.split("/").map(encodeURIComponent).join("/") : "");
const parentOf = (p: string) => p.split("/").slice(0, -1).join("/");
const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

type Upload = { id: number; rel: string; target: string; file: File; loaded: number; state: "queued" | "uploading" | "done" | "exists" | "error"; error?: string };

export function FilesPage({ pathname }: { pathname: string }) {
  const dir = dirOf(pathname);
  const [entries, setEntries] = useState<Entry[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [dragging, setDragging] = useState(false);
  const [dialog, setDialog] = useState<null | { kind: "mkdir" } | { kind: "rename"; entry: Entry } | { kind: "move"; paths: string[] } | { kind: "delete"; entries: Entry[] }>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const folderInput = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    try {
      const r = await listDir(dir);
      setEntries(r.entries);
      setError(null);
    } catch (e) {
      setEntries([]);
      setError(e instanceof FileError && e.status === 404 ? `No such folder: ${dir}` : errText(e));
    }
  }, [dir]);
  useEffect(() => {
    setEntries(null);
    setSelected(new Set());
    load();
  }, [load]);
  const indexed = useLibraryStatus(entries);

  // ---- uploads: three at a time; a name that exists waits for "Replace"
  const queue = useRef<Upload[]>([]);
  const active = useRef(0);
  const nextId = useRef(1);
  const patch = (id: number, p: Partial<Upload>) => setUploads((us) => us.map((u) => (u.id === id ? { ...u, ...p } : u)));
  const pump = useCallback(() => {
    while (active.current < 3 && queue.current.length) {
      const u = queue.current.shift()!;
      active.current++;
      patch(u.id, { state: "uploading" });
      upload(u.target, u.file, { overwrite: u.state === "exists", onProgress: (loaded) => patch(u.id, { loaded }) })
        .then(() => patch(u.id, { state: "done", loaded: u.file.size }))
        .catch((e) => patch(u.id, e instanceof FileError && e.status === 409 ? { state: "exists", error: e.message } : { state: "error", error: errText(e) }))
        .finally(() => {
          active.current--;
          if (!queue.current.length && active.current === 0) load();
          pump();
        });
    }
  }, [load]);

  async function enqueue(files: Pending[], dirs: string[] = []) {
    for (const d of dirs) await mkdir(joinPath(dir, d)).catch(() => {}); // empty folders too; existing ones are fine
    const items: Upload[] = files.map((f) => ({ id: nextId.current++, rel: f.rel, target: joinPath(dir, f.rel), file: f.file, loaded: 0, state: "queued" }));
    setUploads((us) => [...us.filter((u) => u.state !== "done"), ...items]);
    queue.current.push(...items);
    if (dirs.length && !files.length) load();
    pump();
  }
  const overwrite = (u: Upload) => {
    const again = { ...u, state: "exists" as const, loaded: 0 };
    patch(u.id, { state: "queued", loaded: 0, error: undefined });
    queue.current.push(again);
    pump();
  };

  // ---- selection
  const toggle = (p: string) =>
    setSelected((s) => {
      const n = new Set(s);
      if (n.has(p)) n.delete(p);
      else n.add(p);
      return n;
    });
  const all = entries?.length ? entries.every((e) => selected.has(e.path)) : false;
  const chosen = entries?.filter((e) => selected.has(e.path)) ?? [];

  const open = (e: Entry) => (e.kind === "dir" ? navigate(hrefOf(e.path)) : window.open(contentUrl(e.path), "_blank", "noopener"));

  return (
    <Container size="4" px="5" py="6">
      <Flex
        direction="column"
        gap="4"
        className="relative min-h-[60vh]"
        onDragOver={(e) => {
          if (e.dataTransfer.types.includes("Files")) {
            e.preventDefault();
            setDragging(true);
          }
        }}
        onDragLeave={(e) => {
          if (e.currentTarget === e.target) setDragging(false);
        }}
        onDrop={async (e) => {
          e.preventDefault();
          setDragging(false);
          const { files, dirs } = await fromDrop(e.dataTransfer);
          enqueue(files, dirs);
        }}
      >
        <Flex align="center" justify="between" gap="3" wrap="wrap">
          <Breadcrumb dir={dir} />
          <Flex gap="2">
            <Button variant="soft" color="gray" onClick={() => setDialog({ kind: "mkdir" })}>
              <PlusIcon />
              New folder
            </Button>
            <DropdownMenu.Root>
              <DropdownMenu.Trigger>
                <Button>
                  <UploadIcon />
                  Upload
                  <DropdownMenu.TriggerIcon />
                </Button>
              </DropdownMenu.Trigger>
              <DropdownMenu.Content>
                <DropdownMenu.Item onSelect={() => fileInput.current?.click()}>Upload files</DropdownMenu.Item>
                <DropdownMenu.Item onSelect={() => folderInput.current?.click()}>Upload folder</DropdownMenu.Item>
              </DropdownMenu.Content>
            </DropdownMenu.Root>
          </Flex>
        </Flex>
        <input
          ref={fileInput}
          type="file"
          multiple
          hidden
          onChange={(e) => {
            if (e.target.files) enqueue(fromInput(e.target.files));
            e.target.value = "";
          }}
        />
        <input
          ref={folderInput}
          type="file"
          hidden
          {...({ webkitdirectory: "", directory: "" } as object)}
          onChange={(e) => {
            if (e.target.files) enqueue(fromInput(e.target.files));
            e.target.value = "";
          }}
        />

        {chosen.length > 0 && (
          <Flex align="center" gap="3">
            <Text size="2" color="gray">
              {chosen.length} selected
            </Text>
            <Button size="1" variant="soft" color="gray" onClick={() => setDialog({ kind: "move", paths: chosen.map((e) => e.path) })}>
              <MoveIcon />
              Move
            </Button>
            <Button size="1" variant="soft" color="red" onClick={() => setDialog({ kind: "delete", entries: chosen })}>
              <TrashIcon />
              Delete
            </Button>
            <Button size="1" variant="ghost" color="gray" onClick={() => setSelected(new Set())}>
              Clear selection
            </Button>
          </Flex>
        )}

        {uploads.length > 0 && <Uploads uploads={uploads} onOverwrite={overwrite} onClear={() => setUploads((us) => us.filter((u) => u.state !== "done"))} />}

        {error && (
          <Callout.Root color="red">
            <Callout.Text>{error}</Callout.Text>
          </Callout.Root>
        )}

        {entries === null ? (
          <Flex justify="center" py="9">
            <Spinner />
          </Flex>
        ) : entries.length === 0 && !error ? (
          <Flex direction="column" align="center" gap="2" py="9">
            <FolderIcon width="28" height="28" color="var(--gray-9)" />
            <Text size="3" weight="medium">
              This folder is empty
            </Text>
            <Text size="2" color="gray">
              Drop files or folders here, or use Upload at the top right
            </Text>
          </Flex>
        ) : (
          entries.length > 0 && (
            <Table.Root size="2">
              <Table.Header>
                <Table.Row>
                  <Table.ColumnHeaderCell width="36px">
                    <Checkbox checked={all} onCheckedChange={(v) => setSelected(v ? new Set(entries.map((e) => e.path)) : new Set())} aria-label="Select all" />
                  </Table.ColumnHeaderCell>
                  <Table.ColumnHeaderCell>Name</Table.ColumnHeaderCell>
                  <Table.ColumnHeaderCell width="200px">Search index</Table.ColumnHeaderCell>
                  <Table.ColumnHeaderCell width="110px" justify="end">
                    Size
                  </Table.ColumnHeaderCell>
                  <Table.ColumnHeaderCell width="170px">Modified</Table.ColumnHeaderCell>
                  <Table.ColumnHeaderCell width="48px" />
                </Table.Row>
              </Table.Header>
              <Table.Body>
                {entries.map((e) => (
                  <Table.Row key={e.path} align="center">
                    <Table.Cell>
                      <Checkbox checked={selected.has(e.path)} onCheckedChange={() => toggle(e.path)} aria-label={`Select ${e.name}`} />
                    </Table.Cell>
                    <Table.Cell>
                      <button type="button" onClick={() => open(e)} className="flex cursor-pointer items-center gap-2 text-left hover:underline">
                        <KindIcon entry={e} />
                        <Text size="2">{e.name}</Text>
                      </button>
                    </Table.Cell>
                    <Table.Cell>{e.kind === "file" && <IndexBadge state={indexed?.get(e.path)} known={indexed !== null} />}</Table.Cell>
                    <Table.Cell justify="end">
                      <Text size="2" color="gray" className="tabular-nums">
                        {e.kind === "file" ? formatSize(e.size) : ""}
                      </Text>
                    </Table.Cell>
                    <Table.Cell>
                      <Text size="2" color="gray" className="tabular-nums">
                        {formatTime(e.modified)}
                      </Text>
                    </Table.Cell>
                    <Table.Cell>
                      <DropdownMenu.Root>
                        <DropdownMenu.Trigger>
                          <IconButton variant="ghost" color="gray" size="1" aria-label={`Actions for ${e.name}`}>
                            <DotsHorizontalIcon />
                          </IconButton>
                        </DropdownMenu.Trigger>
                        <DropdownMenu.Content align="end">
                          {e.kind === "file" && (
                            <DropdownMenu.Item asChild>
                              <a href={contentUrl(e.path, true)}>
                                <DownloadIcon />
                                Download
                              </a>
                            </DropdownMenu.Item>
                          )}
                          <DropdownMenu.Item onSelect={() => setDialog({ kind: "rename", entry: e })}>
                            <Pencil1Icon />
                            Rename
                          </DropdownMenu.Item>
                          <DropdownMenu.Item onSelect={() => setDialog({ kind: "move", paths: [e.path] })}>
                            <MoveIcon />
                            Move to…
                          </DropdownMenu.Item>
                          <DropdownMenu.Separator />
                          <DropdownMenu.Item color="red" onSelect={() => setDialog({ kind: "delete", entries: [e] })}>
                            <TrashIcon />
                            Delete
                          </DropdownMenu.Item>
                        </DropdownMenu.Content>
                      </DropdownMenu.Root>
                    </Table.Cell>
                  </Table.Row>
                ))}
              </Table.Body>
            </Table.Root>
          )
        )}

        {dragging && (
          <Box className="pointer-events-none absolute inset-0 flex items-center justify-center rounded-[var(--radius-4)] border-2 border-dashed border-[var(--accent-8)] bg-[var(--accent-a2)]">
            <Text size="3" weight="medium" color="cyan">
              Drop to upload to “{dir || "Files"}”
            </Text>
          </Box>
        )}
      </Flex>

      {dialog?.kind === "mkdir" && (
        <NameDialog
          title="New folder"
          initial=""
          onClose={() => setDialog(null)}
          onSubmit={async (name) => {
            await mkdir(joinPath(dir, name));
            load();
          }}
        />
      )}
      {dialog?.kind === "rename" && (
        <NameDialog
          title={`Rename “${dialog.entry.name}”`}
          initial={dialog.entry.name}
          onClose={() => setDialog(null)}
          onSubmit={async (name) => {
            await move(dialog.entry.path, joinPath(parentOf(dialog.entry.path), name));
            load();
          }}
        />
      )}
      {dialog?.kind === "move" && (
        <MoveDialog
          paths={dialog.paths}
          initial={dir}
          onClose={() => setDialog(null)}
          onDone={() => {
            setSelected(new Set());
            load();
          }}
        />
      )}
      {dialog?.kind === "delete" && (
        <DeleteDialog
          entries={dialog.entries}
          onClose={() => setDialog(null)}
          onDone={() => {
            setSelected(new Set());
            load();
          }}
        />
      )}
    </Container>
  );
}

function Breadcrumb({ dir }: { dir: string }) {
  const parts = dir ? dir.split("/") : [];
  const crumb = (label: string, to: string, last: boolean) =>
    last ? (
      <Text key={to} size="4" weight="bold">
        {label}
      </Text>
    ) : (
      <a key={to} href={hrefOf(to)} onClick={linkTo(hrefOf(to))} className="text-[var(--gray-11)] hover:text-[var(--gray-12)]">
        <Text size="4">{label}</Text>
      </a>
    );
  const out: ReactNode[] = [crumb("Files", "", parts.length === 0)];
  parts.forEach((p, i) => {
    out.push(
      <Text key={`s${i}`} size="4" color="gray">
        /
      </Text>,
    );
    out.push(crumb(p, parts.slice(0, i + 1).join("/"), i === parts.length - 1));
  });
  return (
    <Flex align="center" gap="2" wrap="wrap">
      {out}
    </Flex>
  );
}

/** Radix Icons has no folder: one drawn in its style (15×15, 1px line). */
export function FolderIcon(props: React.SVGProps<SVGSVGElement>) {
  return (
    <svg width="15" height="15" viewBox="0 0 15 15" fill="none" aria-hidden {...props}>
      <path d="M1.5 3.5a1 1 0 0 1 1-1h3.3l1.5 1.5h5.2a1 1 0 0 1 1 1v6.5a1 1 0 0 1-1 1h-10a1 1 0 0 1-1-1v-8Z" stroke="currentColor" strokeLinejoin="round" />
    </svg>
  );
}

/** Every file's state in the search library; polled quickly while something is being indexed or a file in view has
 * no state yet (just uploaded), slowly otherwise. null: the engine cannot be reached. */
function useLibraryStatus(entries: Entry[] | null): Map<string, IndexState> | null {
  const [states, setStates] = useState<Map<string, IndexState> | null>(null);
  const [busy, setBusy] = useState(true);
  const files = (entries ?? []).filter((e) => e.kind === "file").map((e) => e.path).join("\n");
  useEffect(() => {
    let stop = false;
    let timer = 0;
    const tick = async () => {
      let wait = 15000;
      try {
        const s = await libraryStatus();
        const m = new Map(s.files.map((f) => [f.path, f]));
        if (stop) return;
        setStates(m);
        const missing = files.split("\n").some((p) => p && !m.has(p));
        const b = s.syncing || s.files.some((f) => f.status === "indexing" || f.transcribing) || missing;
        setBusy(b);
        if (b) wait = 1200;
      } catch {
        if (!stop) setStates(null);
      }
      if (!stop) timer = window.setTimeout(tick, wait);
    };
    tick();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, [files, busy]);
  return states;
}

function IndexBadge({ state, known }: { state?: IndexState; known: boolean }) {
  if (!known) return null;
  if (!state || state.status === "indexing")
    return (
      <Flex align="center" gap="2">
        <Spinner size="1" />
        <Text size="1" color="gray">
          Indexing
        </Text>
      </Flex>
    );
  if (state.status === "indexed" && state.transcribing)
    return (
      <Tooltip content="Scanned pages are read by the model; the rest of the file is searchable already">
        <Flex align="center" gap="2">
          <Spinner size="1" />
          <Text size="1" color="gray" className="tabular-nums">
            Transcribing {state.transcribing.done}/{state.transcribing.total} pages
          </Text>
        </Flex>
      </Tooltip>
    );
  if (state.status === "indexed")
    return (
      <Badge color="green" variant="soft">
        Indexed · {state.passages} {state.passages === 1 ? "passage" : "passages"}
      </Badge>
    );
  if (state.status === "unsupported")
    return (
      <Tooltip content="Indexed formats: .pdf, .docx, .txt, .md, .jsonl">
        <Badge color="gray" variant="soft">
          Not indexed
        </Badge>
      </Tooltip>
    );
  return (
    <Tooltip content={state.error || "Could not be indexed"}>
      <Badge color="red" variant="soft">
        Error
      </Badge>
    </Tooltip>
  );
}

function KindIcon({ entry }: { entry: Entry }) {
  if (entry.kind === "dir") return <FolderIcon color="var(--accent-11)" />;
  if (/\.(png|jpe?g|gif|webp|svg|bmp|tiff?)$/i.test(entry.name)) return <ImageIcon color="var(--gray-11)" />;
  if (/\.(txt|md|jsonl?|csv|tsv|html?|xml|pdf|docx?)$/i.test(entry.name)) return <FileTextIcon color="var(--gray-11)" />;
  return <FileIcon color="var(--gray-11)" />;
}

function Uploads({ uploads, onOverwrite, onClear }: { uploads: Upload[]; onOverwrite: (u: Upload) => void; onClear: () => void }) {
  const done = uploads.filter((u) => u.state === "done").length;
  return (
    <Card size="1">
      <Flex direction="column" gap="2">
        <Flex align="center" justify="between">
          <Text size="2" weight="medium">
            Uploaded {done}/{uploads.length}
          </Text>
          {done > 0 && (
            <Button size="1" variant="ghost" color="gray" onClick={onClear}>
              Clear finished
            </Button>
          )}
        </Flex>
        <Box className="max-h-56 overflow-y-auto">
          <Flex direction="column" gap="2">
            {uploads.map((u) => (
              <Flex key={u.id} align="center" gap="3">
                <Box className="w-4 shrink-0">
                  {u.state === "done" ? (
                    <CheckCircledIcon color="var(--accent-9)" />
                  ) : u.state === "error" || u.state === "exists" ? (
                    <CrossCircledIcon color="var(--red-9)" />
                  ) : u.state === "uploading" ? (
                    <Spinner size="1" />
                  ) : null}
                </Box>
                <Text size="1" className="min-w-0 flex-1 truncate">
                  {u.rel}
                </Text>
                {u.state === "uploading" && <Progress value={u.file.size ? (u.loaded / u.file.size) * 100 : 0} size="1" className="w-32" />}
                <Text size="1" color="gray" className="w-20 shrink-0 text-right tabular-nums">
                  {formatSize(u.file.size)}
                </Text>
                {u.state === "exists" && (
                  <Button size="1" variant="soft" color="gray" onClick={() => onOverwrite(u)}>
                    Exists — replace
                  </Button>
                )}
                {u.state === "error" && (
                  <Text size="1" color="red">
                    {u.error}
                  </Text>
                )}
              </Flex>
            ))}
          </Flex>
        </Box>
      </Flex>
    </Card>
  );
}

function NameDialog({ title, initial, onClose, onSubmit }: { title: string; initial: string; onClose: () => void; onSubmit: (name: string) => Promise<void> }) {
  const [name, setName] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const valid = name.trim() && !name.includes("/") && name.trim() !== initial;
  return (
    <Dialog.Root open onOpenChange={(o) => !o && onClose()}>
      <Dialog.Content maxWidth="420px">
        <Dialog.Title>{title}</Dialog.Title>
        <form
          onSubmit={async (e) => {
            e.preventDefault();
            if (!valid) return;
            setBusy(true);
            try {
              await onSubmit(name.trim());
              onClose();
            } catch (err) {
              setError(errText(err));
              setBusy(false);
            }
          }}
        >
          <Flex direction="column" gap="3">
            <TextField.Root autoFocus value={name} onChange={(e) => setName(e.target.value)} placeholder="Name" />
            {name.includes("/") && (
              <Text size="1" color="red">
                A name cannot contain /
              </Text>
            )}
            {error && (
              <Text size="1" color="red">
                {error}
              </Text>
            )}
            <Flex justify="end" gap="2">
              <Dialog.Close>
                <Button type="button" variant="soft" color="gray">
                  Cancel
                </Button>
              </Dialog.Close>
              <Button type="submit" loading={busy} disabled={!valid}>
                OK
              </Button>
            </Flex>
          </Flex>
        </form>
      </Dialog.Content>
    </Dialog.Root>
  );
}

function MoveDialog({ paths, initial, onClose, onDone }: { paths: string[]; initial: string; onClose: () => void; onDone: () => void }) {
  const [target, setTarget] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const dest = target.trim().replace(/^\/+|\/+$/g, "");
  return (
    <Dialog.Root open onOpenChange={(o) => !o && onClose()}>
      <Dialog.Content maxWidth="460px">
        <Dialog.Title>Move {paths.length} item{paths.length === 1 ? "" : "s"}</Dialog.Title>
        <Dialog.Description size="2" color="gray" mb="3">
          Path of the target folder, such as “docs/2026”; leave empty for the root. Missing folders are created.
        </Dialog.Description>
        <form
          onSubmit={async (e) => {
            e.preventDefault();
            setBusy(true);
            const failed: string[] = [];
            for (const p of paths) {
              const name = p.split("/").at(-1)!;
              if (parentOf(p) === dest) continue;
              await move(p, joinPath(dest, name)).catch((err) => failed.push(`${name}：${errText(err)}`));
            }
            setBusy(false);
            onDone();
            if (failed.length) setError(failed.join("\n"));
            else onClose();
          }}
        >
          <Flex direction="column" gap="3">
            <TextField.Root autoFocus value={target} onChange={(e) => setTarget(e.target.value)} placeholder="Root" />
            {error && (
              <Text size="1" color="red" className="whitespace-pre-wrap">
                {error}
              </Text>
            )}
            <Flex justify="end" gap="2">
              <Dialog.Close>
                <Button type="button" variant="soft" color="gray">
                  Cancel
                </Button>
              </Dialog.Close>
              <Button type="submit" loading={busy}>
                Move
              </Button>
            </Flex>
          </Flex>
        </form>
      </Dialog.Content>
    </Dialog.Root>
  );
}

function DeleteDialog({ entries, onClose, onDone }: { entries: Entry[]; onClose: () => void; onDone: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const dirs = entries.filter((e) => e.kind === "dir").length;
  const names = entries.map((e) => e.name);
  return (
    <AlertDialog.Root open onOpenChange={(o) => !o && onClose()}>
      <AlertDialog.Content maxWidth="440px">
        <AlertDialog.Title>Delete {entries.length === 1 ? `“${names[0]}”` : `${entries.length} items`}?</AlertDialog.Title>
        <AlertDialog.Description size="2">
          {entries.length > 1 && (
            <Text as="p" color="gray" mb="2">
              {names.slice(0, 5).join(", ")}
              {names.length > 5 ? ` and ${names.length - 5} more` : ""}
            </Text>
          )}
          {dirs > 0 ? "Everything inside the folders goes too. " : ""}This cannot be undone.
        </AlertDialog.Description>
        {error && (
          <Text as="p" size="1" color="red" mt="2" className="whitespace-pre-wrap">
            {error}
          </Text>
        )}
        <Flex justify="end" gap="2" mt="4">
          <AlertDialog.Cancel>
            <Button variant="soft" color="gray">
              Cancel
            </Button>
          </AlertDialog.Cancel>
          <Button
            color="red"
            loading={busy}
            onClick={async () => {
              setBusy(true);
              const failed: string[] = [];
              for (const e of entries) await remove(e.path, true).catch((err) => failed.push(`${e.name}：${errText(err)}`));
              setBusy(false);
              onDone();
              if (failed.length) setError(failed.join("\n"));
              else onClose();
            }}
          >
            Delete
          </Button>
        </Flex>
      </AlertDialog.Content>
    </AlertDialog.Root>
  );
}
