# mag-gateway

The public HTTP side of MAG, one Rust binary. It serves the file manager and the built frontend itself,
and forwards every other `/api/*` request (search, indexes, history, health) to the Python engine
(`mag serve`), which keeps the models and the search pipeline on the GPU.

```
browser ──HTTP──▶ mag-gateway ──local HTTP──▶ mag serve (Python) ──▶ vLLM ×2 + tool server
                   │ files, frontend
                   └─ object_store: local disk (default) / S3 / OSS / MinIO
```

## Run

```bash
cargo build --release
./target/release/mag-gateway --data ./mag_data --engine http://127.0.0.1:9603 --dist ../web/dist
```

| flag | env | default | |
|---|---|---|---|
| `--listen` | `MAG_LISTEN` | `127.0.0.1:9610` | no authentication yet: keep it on 127.0.0.1, reach it over an SSH tunnel |
| `--data` | `MAG_DATA` | `./mag_data` | local file storage defaults to `DATA/files` |
| `--storage` | `MAG_STORAGE` | `DATA/files` | a directory, `s3://bucket/prefix`, or `memory://` (tests) |
| `--engine` | `MAG_ENGINE` | `http://127.0.0.1:9603` | the Python engine (`mag serve` binds `MAG_PORT_BASE+3`) |
| `--dist` | `MAG_DIST` | none | built frontend; unknown paths get `index.html` (client-side routes) |
| `--max-upload-mb` | `MAG_MAX_UPLOAD_MB` | `10240` | largest upload |

S3-compatible storage reads the usual variables: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`,
and `AWS_ENDPOINT` for a non-AWS service, e.g. Alibaba OSS
(`AWS_ENDPOINT=https://oss-cn-beijing.aliyuncs.com AWS_VIRTUAL_HOSTED_STYLE_REQUEST=true`) or MinIO
(`AWS_ENDPOINT=http://127.0.0.1:9000 AWS_ALLOW_HTTP=true`). The S3 path is built on `object_store` and has
not been run against a real bucket yet; the tests cover the local-disk and in-memory backends.

`GET /api/gateway/health` reports the storage backend and whether the engine answers.
The file API is in [../API.md](../API.md#files-gateway).

## Files: how they are stored

- One key space with `/` as the folder separator; a folder exists while something is under it. An empty
  folder made with `mkdir` holds a hidden zero-byte `.keep` (so `.keep` is a reserved name).
- Names are stored percent-encoded where object stores dislike a character (`% # [ ] { } ~ " < > | \ ^` and
  control characters); the API always shows the original names (Chinese, spaces etc. are kept as is).
- Uploads stream to the backend in 8 MiB parts (multipart on S3, a temporary file renamed at the end on
  disk), so a failed or oversized upload leaves nothing behind.
- On local disk, directories left empty by a move or delete are removed, so folders behave the same on
  every backend.
- HTML, SVG, XML and JavaScript files are always served as downloads (`Content-Disposition: attachment`,
  `nosniff`), so an uploaded page cannot run on the gateway's origin.

## Test

```bash
cargo test     # unit tests + tests/api.rs: every file operation on the in-memory and local-disk backends, and forwarding to a mock engine
```
