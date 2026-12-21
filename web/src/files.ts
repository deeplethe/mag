// Client for the gateway's file API (package/API.md, "Files (gateway)"). Paths are "/"-separated, relative to the
// storage root; "" is the root folder.

export type Entry = { name: string; path: string; kind: "file" | "dir"; size?: number; modified?: string; etag?: string };

export class FileError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

const join = (dir: string, name: string) => (dir ? `${dir}/${name}` : name);
export { join as joinPath };

/** A path as URL segments (each percent-encoded, "/" kept). */
const encPath = (p: string) => p.split("/").filter(Boolean).map(encodeURIComponent).join("/");

async function json<T>(r: Response): Promise<T> {
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new FileError(r.status, (body as { error?: string }).error ?? r.statusText);
  return body as T;
}

const post = (url: string, body: unknown) =>
  fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const listDir = (path: string) => fetch(`/api/files?path=${encodeURIComponent(path)}`).then((r) => json<{ path: string; entries: Entry[] }>(r));
export const mkdir = (path: string) => post("/api/files/mkdir", { path }).then((r) => json<Entry>(r));
export const move = (from: string, to: string, overwrite = false) => post("/api/files/move", { from, to, overwrite }).then((r) => json<{ count: number }>(r));
export const remove = (path: string, recursive = false) =>
  fetch(`/api/files?path=${encodeURIComponent(path)}&recursive=${recursive}`, { method: "DELETE" }).then((r) => json<{ count: number }>(r));
export const contentUrl = (path: string, download = false) => `/api/files/content/${encPath(path)}${download ? "?download=true" : ""}`;

/** Upload one file (the body is the file, streamed). XHR rather than fetch: fetch reports no upload progress. */
export function upload(
  path: string,
  file: File,
  opts: { overwrite?: boolean; onProgress?: (loaded: number) => void; signal?: AbortSignal } = {},
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", `/api/files/content/${encPath(path)}${opts.overwrite ? "?overwrite=true" : ""}`);
    xhr.upload.onprogress = (e) => opts.onProgress?.(e.loaded);
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) return resolve();
      let msg = xhr.statusText;
      try {
        msg = JSON.parse(xhr.responseText).error ?? msg;
      } catch {
        /* not JSON */
      }
      reject(new FileError(xhr.status, msg));
    };
    xhr.onerror = () => reject(new FileError(0, "Network error"));
    xhr.onabort = () => reject(new FileError(0, "Cancelled"));
    opts.signal?.addEventListener("abort", () => xhr.abort());
    xhr.send(file);
  });
}

/** A file to upload, with its path relative to the folder it is dropped into ("a/b/c.txt" for a dropped folder). */
export type Pending = { file: File; rel: string };

/** Files chosen with <input webkitdirectory> or <input multiple>: keep the folder structure when there is one. */
export function fromInput(list: FileList): Pending[] {
  return Array.from(list).map((file) => ({ file, rel: file.webkitRelativePath || file.name }));
}

/** Everything dropped: files, and folders walked recursively. Also the folders, so empty ones are created too. */
export async function fromDrop(dt: DataTransfer): Promise<{ files: Pending[]; dirs: string[] }> {
  // the entries must be taken synchronously, before the first await: the DataTransfer is emptied after the event
  const roots = Array.from(dt.items)
    .map((it) => (it.kind === "file" ? it.webkitGetAsEntry() : null))
    .filter((e): e is FileSystemEntry => e !== null);
  const files: Pending[] = [];
  const dirs: string[] = [];
  const fileOf = (e: FileSystemFileEntry) => new Promise<File>((res, rej) => e.file(res, rej));
  const readAll = async (d: FileSystemDirectoryEntry) => {
    const reader = d.createReader();
    const out: FileSystemEntry[] = [];
    for (;;) {
      const batch = await new Promise<FileSystemEntry[]>((res, rej) => reader.readEntries(res, rej));
      if (!batch.length) return out;
      out.push(...batch); // readEntries returns at most 100 at a time
    }
  };
  const walk = async (e: FileSystemEntry, prefix: string) => {
    const rel = prefix ? `${prefix}/${e.name}` : e.name;
    if (e.isFile) files.push({ file: await fileOf(e as FileSystemFileEntry), rel });
    else if (e.isDirectory) {
      dirs.push(rel);
      for (const c of await readAll(e as FileSystemDirectoryEntry)) await walk(c, rel);
    }
  };
  if (!roots.length) return { files: Array.from(dt.files).map((file) => ({ file, rel: file.name })), dirs }; // no entry API: plain files
  for (const r of roots) await walk(r, "");
  return { files, dirs };
}

export function formatSize(n?: number): string {
  if (n === undefined) return "";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  let v = n;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return i === 0 ? `${n} B` : `${v.toFixed(v < 10 ? 1 : 0)} ${units[i]}`;
}

export function formatTime(iso?: string): string {
  if (!iso) return "";
  return new Date(iso).toLocaleString("en-US", { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}

/** How the search library sees each file (GET /api/library/status, from the engine). */
export type IndexState = {
  path: string;
  status: "indexing" | "indexed" | "unsupported" | "error";
  error?: string | null;
  passages: number;
  /** PDF pages without a text layer, and while the model transcribes them, how far it is */
  scanned_pages?: number;
  transcribing?: { done: number; total: number };
};
export type LibraryStatus = { passages: number; files: IndexState[]; syncing: boolean };
export const libraryStatus = () => fetch("/api/library/status").then((r) => json<LibraryStatus>(r));
