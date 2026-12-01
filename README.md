# mediadig

Search local images, GIFs, videos, PDFs, and documents by visible text or by meaning. Everything runs offline on Linux with an NVIDIA GPU.

```text
$ uv run mediadig search "cat falling off table"
  4.812  meaning   00:14  /home/user/Videos/clip.mp4
  3.640  both          -  /home/user/Pictures/cat-desk.png  | why is the cat on the table again
  2.915  meaning     p.3  /home/user/Documents/pet-notes.pdf
```

- **Text and meaning search.** Search text inside images, video frames, scanned PDFs, DOCX, and TXT files, or describe a scene in plain words.
- **Timestamps and page numbers.** Results include the matching timestamp in videos and GIFs and the matching page in PDFs.
- **Type filters.** Add a word such as `vid`, `img`, `gif`, `pdf`, or `doc` at the start or end of a query to limit results to that file type.
- **Automatic updates.** The background daemon watches your folders, indexes changes, and keeps the index in memory.
- **Noctalia launcher plugin.** Search from the Noctalia launcher and open matched videos at the matching timestamp.

## Requirements

| Requirement | Details |
| --- | --- |
| Operating system | Linux with `fcntl`, UNIX domain sockets, and `XDG_RUNTIME_DIR` |
| GPU | NVIDIA GPU with CUDA; no CPU fallback |
| Python | Python 3.12 or newer and `uv` |
| System binaries | `ffmpeg`, `ffprobe`, and `llama-server` from llama.cpp with multimodal EmbeddingGemma 2 support |
| Model weights | `embeddinggemma-2-Q8_0.gguf` and `mmproj-embeddinggemma-2-Q8_0.gguf` |

## Installation

1. Clone the repository and install Python dependencies:

   ```bash
   git clone https://github.com/tzavo/mediadig.git
   cd mediadig
   uv sync
   ```

   Install `ffmpeg`, `ffprobe`, and `llama-server` with your package manager or build them from source so they are on your `PATH`.

2. Download both [EmbeddingGemma 2 GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF) files into `~/.local/share/mediadig/models/`:

   - [`embeddinggemma-2-Q8_0.gguf`](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-Q8_0.gguf)
   - [`mmproj-embeddinggemma-2-Q8_0.gguf`](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main/mmproj-embeddinggemma-2-Q8_0.gguf)

   RapidOCR downloads its OCR models into `~/.local/share/mediadig/ocr-models/` on the first index run.

3. Create `~/.config/mediadig/config.toml` and list the folders to index:

   ```toml
   roots = ["~/Pictures", "~/Documents"]
   ```

4. Start a persistent text-only `llama-server` on the query socket to enable meaning search at query time:

   ```bash
   mkdir -p "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/mediadig-embed"
   llama-server \
     -m ~/.local/share/mediadig/models/embeddinggemma-2-Q8_0.gguf \
     --embeddings \
     --host "${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/mediadig-embed/embed.sock"
   ```

   This step is optional. Without this server, `mediadig` still searches OCR text and document text.

## Usage

Start the background daemon. It indexes your configured folders on startup, watches them for changes, and answers search queries:

```bash
uv run mediadig serve
```

In another terminal, search your files or check daemon status:

```bash
uv run mediadig search "cat falling off table"
uv run mediadig search "vid dog" -n 5 --min 1.5 --json
uv run mediadig status
```

To test on a small folder without touching your main index, run a one-shot index pass and query it directly with `--local`:

```bash
uv run mediadig index --roots ~/Pictures --data-dir /tmp/md-test --limit 20
uv run mediadig search "invoice" --local --data-dir /tmp/md-test
```

### Query filters

Put a type word at the start or end of a multi-word query to limit results to that kind. Supported words include `img`, `photo`, `vid`, `gif`, `pdf`, `docx`, `txt`, and `doc`, plus Czech equivalents such as `fotky`, `obrazek`, `videa`, and `dokument`. Elsewhere in the query, these words match normal text.

### Commands

| Command | What it does |
| --- | --- |
| `uv run mediadig serve` | Watch configured folders, run incremental indexing, and serve queries over a UNIX socket. Accepts `--roots` and `--data-dir`. |
| `uv run mediadig index` | Run one indexing pass and exit. Accepts `--roots`, `--data-dir`, and `--limit N`. |
| `uv run mediadig search <query>` | Query the running daemon, or read SQLite directly with `--local`. Accepts `-n`, `--min`, `--json`, and `--data-dir`. |
| `uv run mediadig status` | Print indexed file counts, error counts, and daemon state as JSON. Accepts `--data-dir`. |

Passing `--data-dir` to `serve`, `index`, `search`, or `status` isolates the SQLite index, thumbnail cache, and daemon socket path.

## Noctalia plugin

This repository is also a Noctalia v5 plugin source for plugin ID `tzavo/mediadig`. The plugin requires `curl`, `mpv`, `xdg-open`, and a running `mediadig serve` daemon.

```bash
noctalia msg plugins source add mediadig git https://github.com/tzavo/mediadig.git
noctalia msg plugins enable tzavo/mediadig
```

From a local checkout, register the folder with `noctalia msg plugins source add mediadig path /path/to/mediadig` or copy `mediadig/` into `~/.local/share/noctalia/plugins/mediadig`.

Once enabled, type `/md <query>` in the launcher for up to 30 results, or type at least 3 characters in global launcher search for up to 6 matches. See [mediadig/README.md](mediadig/README.md) for plugin details.

## Supported files

| Type | Extensions | Behavior and limits |
| --- | --- | --- |
| Images | `.jpg`, `.jpeg`, `.jfif`, `.png`, `.webp` | Extracts OCR text and creates one visual embedding per image. |
| Videos and GIFs | `.mp4`, `.webm`, `.mov`, `.mkv`, `.m4v`, `.gif` | Samples one frame every 2 seconds and drops duplicate frames. Skips files longer than 10 minutes. |
| PDFs | `.pdf` | Extracts text on text pages. Renders scanned pages for OCR and visual embeddings. Stops after 500 pages. |
| Documents | `.docx`, `.txt` | Splits text into 1800-character chunks with a 200-character overlap. Rejects `.txt` files larger than 5 MB. |

## How it works

`mediadig` uses two processes so VRAM stays free between index runs:

- `mediadig index` starts a temporary multimodal `llama-server` with [EmbeddingGemma 2](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF), indexes new or changed files into `~/.local/share/mediadig/index.sqlite`, writes thumbnails to `~/.cache/mediadig/thumbs/`, and exits.
- `mediadig serve` keeps the index in memory, watches your folders, starts `mediadig index` when files change, and answers HTTP requests over `$XDG_RUNTIME_DIR/mediadig/search.sock`.

Search combines cosine similarity over those embeddings with RapidFuzz word matching. If `$XDG_RUNTIME_DIR/mediadig-embed/embed.sock` is unreachable, search falls back to word matching.

OCR uses RapidOCR PP-OCRv6 multilingual models. Text normalization strips diacritics, and stopwords and type filters include English and Czech.

The daemon exposes two JSON endpoints on its UNIX socket:

- `GET /search?q=<query>&n=<1..50>&min=<float>`
- `GET /status`

## License

This project is licensed under the MIT License.
