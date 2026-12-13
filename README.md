# mediadig

Search local images, GIFs, videos, PDFs, and documents by visible text or by meaning. Everything runs offline on Linux, Windows, and macOS with a PySide6 desktop app, a background daemon, and a CLI.

```text
$ uv run mediadig search "cat falling off table"
  4.812  meaning   00:14  /home/user/Videos/clip.mp4
  3.640  both          -  /home/user/Pictures/cat-desk.png  | why is the cat on the table again
  2.915  meaning     p.3  /home/user/Documents/pet-notes.pdf
```

- **Text and meaning search.** Combines OCR and document text matching (English and Czech, diacritic-insensitive, typo-tolerant) with 768-dim multimodal EmbeddingGemma 2 vectors.
- **Desktop app and headless daemon.** The PySide6 GUI connects to a local authenticated daemon that watches folders, indexes changes in a separate worker process, and streams live progress over SSE.
- **Per-folder and per-filetype frame sampling.** Set custom video and GIF frame intervals globally, per extension, per folder, or per folder and extension (`0.25s` to `60.0s`).
- **Cross-hardware inference.** Runs identical EmbeddingGemma 2 GGUF weights through `llama-server` (CUDA, ROCm, Vulkan, Metal, CPU) and PP-OCRv6 ONNX models through ONNX Runtime (CUDA, DirectML, MIGraphX, CPU).

## Requirements

| Requirement | Details |
| --- | --- |
| Operating system | Linux, Windows 10/11 (x86-64), or macOS (Apple Silicon arm64) |
| Python | Python 3.12, 3.13, or 3.14 and `uv` |
| Embedding runtime | `llama-server` from `llama.cpp` (build `b11454` or newer with EmbeddingGemma 2 support) |
| Video/GIF decoding | `ffmpeg` on `PATH` (or the optional `ffmpeg` Python extra on Windows/macOS; `ffprobe` is optional) |
| Model weights | `embeddinggemma-2-Q8_0.gguf` and `mmproj-embeddinggemma-2-Q8_0.gguf` |

## Installation

1. Clone the repository and sync the runtime extra that matches your hardware:

   | Platform and hardware | Command | Embedding backend | OCR backend |
   | --- | --- | --- | --- |
   | Linux or Windows, NVIDIA GPU | `uv sync --extra cuda --extra gui` | `llama-server` CUDA | ONNX Runtime CUDA 13 |
   | Windows, AMD GPU | `uv sync --extra directml --extra gui --extra ffmpeg` | `llama-server` Vulkan (or HIP/ROCm) | ONNX Runtime DirectML |
   | macOS, Apple Silicon (arm64) | `uv sync --extra cpu --extra gui` | `llama-server` Metal | ONNX Runtime CPU (Accelerate/NEON) |
   | Linux, AMD GPU | `uv sync --extra cpu --extra gui` | `llama-server` Vulkan or ROCm | ONNX Runtime CPU (optional MIGraphX overlay) |
   | Any OS, CPU only | `uv sync --extra cpu --extra gui` | `llama-server` CPU | ONNX Runtime CPU |

   For a headless daemon without Qt, omit `--extra gui`. To reduce wheel size when inline video playback is not needed, replace `--extra gui` with `--extra gui-lite` (`PySide6-Essentials`).

   On NixOS, enter `nix-shell` using the included `shell.nix` before launching the PySide6 GUI or running GUI tests so Qt shared libraries (`glib`, `libGL`, `libxkbcommon`, `fontconfig`, `dbus`) are on `LD_LIBRARY_PATH`.

2. Install `llama-server` (and `ffmpeg` if not using `--extra ffmpeg`) so they are on `PATH`, or place them in the mediadig `bin/` data directory. Prebuilt `llama.cpp` releases are published at [ggml-org/llama.cpp/releases](https://github.com/ggml-org/llama.cpp/releases) for CUDA, Vulkan, ROCm/HIP, Metal, and CPU.

3. Download both [EmbeddingGemma 2 GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF) files into your OS data `models/` directory:

   - `embeddinggemma-2-Q8_0.gguf`
   - `mmproj-embeddinggemma-2-Q8_0.gguf`

   Default `models/` paths:
   - Linux: `~/.local/share/mediadig/models/`
   - Windows: `%LOCALAPPDATA%\mediadig\models\`
   - macOS: `~/Library/Application Support/mediadig/models/`

   RapidOCR downloads its PP-OCRv6 multilingual ONNX models into the data directory's `ocr-models/` folder on the first index pass.

4. Verify your binaries, hardware probing, and models:

   ```bash
   uv run mediadig doctor
   ```

## Configuration

Mediadig stores settings in `config.toml` (`~/.config/mediadig/config.toml` on Linux, `%LOCALAPPDATA%\mediadig\config.toml` on Windows, `~/Library/Application Support/mediadig/config.toml` on macOS). Passing `--data-dir <dir>` isolates `config.toml`, `index.sqlite`, locks, logs, thumbnails, and the daemon secret file inside `<dir>`.

```toml
version = 2

[index]
roots = ["~/Pictures", "~/Videos", "~/Documents"]
max_media_seconds = 600

[sample_rates]
default = 2.0

[sample_rates.extensions]
".gif" = 0.5

[sample_rates.directories."/home/user/Videos/Clips"]
default = 1.0

[sample_rates.directories."/home/user/Videos/Clips".extensions]
".mp4" = 0.5

[compute]
device = "auto"
embed_device = "auto"
ocr_device = "auto"

[daemon]
keep_running_on_gui_exit = true
query_embedder = "managed"
query_embedder_idle_seconds = 300
```

### Sample-rate precedence

Video and GIF sampling intervals (`0.25` to `60.0` seconds) resolve in four levels from lowest to highest priority:

1. Global default (`[sample_rates].default`, default `2.0` s)
2. Global extension override (`[sample_rates.extensions]`)
3. Folder default (`[sample_rates.directories."<path>"].default`)
4. Folder and extension override (`[sample_rates.directories."<path>"].extensions`)

Changing a rule marks only the affected videos and GIFs for re-indexing and replaces their frame segments without touching other files.

### Hardware overrides

Set `compute.device` to `auto`, `gpu`, `cpu`, or an explicit backend (`cuda`, `cuda:0`, `rocm`, `vulkan`, `metal`, `dml`). Set `embed_device` or `ocr_device` (`auto`, `cuda`, `dml`, `migraphx`, `coreml`, `cpu`) independently if needed.

- **Linux AMD:** Vulkan embeddings work with standard Mesa RADV drivers and require no ROCm SDK. For GPU OCR on ROCm, ONNX Runtime removed `ROCMExecutionProvider` in 1.23+; install AMD's `MIGraphXExecutionProvider` wheel from `https://repo.radeon.com/rocm/manylinux/` for your host ROCm release, or stay on CPU OCR.
- **Windows AMD:** Use `llama-server` Vulkan for embeddings and `--extra directml` (`DmlExecutionProvider`) for OCR.
- **macOS Apple Silicon:** Embeddings run on Metal (`MTL0`). OCR defaults to ONNX Runtime CPU because PP-OCRv6 uses dynamic tensor shapes that cause CoreML recompilation stalls; `ocr_device = "coreml"` is available as an opt-in override.
- **Low VRAM:** On GPUs with under 4 GiB free VRAM or 8 GiB Macs, the managed query embedder runs on CPU (~15 to 40 ms per query) and OCR shifts to CPU during multimodal indexing to avoid VRAM contention.

## Usage

Launch the desktop app (which attaches to a running daemon or starts one automatically):

```bash
uv run mediadig gui
```

On Windows, the installed `mediadig-gui` script launches without a console window.

### CLI commands

| Command | Description |
| --- | --- |
| `uv run mediadig gui` | Launch the PySide6 desktop client (`--data-dir`, `--no-autostart`, `--minimized`). |
| `uv run mediadig daemon` | Run the loopback HTTP/1.1 daemon in the foreground (`start`, `stop`, `status`, `install-service`, `uninstall-service`). |
| `uv run mediadig index` | Run a one-shot index pass (`--roots`, `--data-dir`, `--limit N`, `--device`). |
| `uv run mediadig search <query>` | Search via the running daemon, or read SQLite directly with `--local` (`-n`, `--min`, `--json`, `--data-dir`). |
| `uv run mediadig status` | Print daemon, indexer, root, and compute status as JSON. |
| `uv run mediadig roots` | List, add, remove, enable, disable, or trigger re-indexing on folders. |
| `uv run mediadig config` | Inspect or update sample rates, compute device, and daemon settings. |
| `uv run mediadig doctor` | Check OS paths, binaries, GPU devices, ONNX Runtime providers, and model weights. |

### Query filters

Add a type word at the end of a multi-word query to limit results to that kind: `img`, `photo`, `vid`, `gif`, `pdf`, `docx`, `txt`, `doc`, or Czech equivalents (`fotky`, `obrazek`, `videa`, `dokument`). Elsewhere in the query, these words search as regular text.

## Architecture and security

- **Loopback HTTP/1.1 with dynamic port.** The daemon binds `127.0.0.1:0` (ephemeral free port) and writes a secret file (`daemon.json`, or `daemon-<sha256[:12]>.json` for custom `--data-dir`) containing the bound port, a 256-bit bearer token, PID, and instance ID.
- **OS-enforced secret permissions.** On Linux and macOS, the runtime directory is `0700` and `daemon.json` is written atomically with `0600` and verified with `O_NOFOLLOW`. On Windows, `daemon.json` is created atomically via Win32 `CreateFileW` with a protected explicit-SID DACL (`D:P(A;;FA;;;{user_sid})(A;;FA;;;SY)`).
- **Hardened local API.** Every endpoint requires `Authorization: Bearer <token>`, validates exact `Host: 127.0.0.1:<port>` (blocking DNS rebinding), and rejects browser `Origin`, `Sec-Fetch-*`, and `OPTIONS` requests (blocking CSRF). `GET /v1/health` uses an `X-Mediadig-Nonce` HMAC challenge-response so clients verify they are talking to the legitimate daemon.
- **Managed query embedder.** By default (`daemon.query_embedder = "managed"`), the daemon lazily starts a text-only `llama-server` on `127.0.0.1:0` authenticated via `--api-key-file` (never `--api-key` in argv) and unloads it after `query_embedder_idle_seconds`. Set `query_embedder = "external"` with `external_embed_url = "http://127.0.0.1:<port>"` to connect to an external loopback server, or `"disabled"` for word-only search.
- **Isolated indexer worker.** Indexing runs in a child process so VRAM and ONNX/llama memory return to the OS when idle or paused.

## Supported files

| Type | Extensions | Behavior and limits |
| --- | --- | --- |
| Images | `.jpg`, `.jpeg`, `.jfif`, `.png`, `.webp` | Runs OCR and creates one visual embedding per image. |
| Videos and GIFs | `.mp4`, `.webm`, `.mov`, `.mkv`, `.m4v`, `.gif` | Samples frames at the resolved per-folder/per-extension interval (`0.25s` to `60.0s`, capped at 2,400 frames) and deduplicates static or near-identical frames. Skips files longer than `max_media_seconds` (default 10 minutes). |
| PDFs | `.pdf` | Extracts text chunks on text pages; renders scanned pages for OCR and visual embeddings. Stops after 500 pages. |
| Documents | `.docx`, `.txt` | Splits text into 1,800-character chunks with 200-character overlap. Skips `.txt` files larger than 5 MiB. |

## Noctalia launcher plugin

This repository includes a Noctalia v5 launcher provider (`mediadig/`, plugin ID `tzavo/mediadig`). The plugin reads the daemon secret file (`$XDG_RUNTIME_DIR/mediadig/daemon.json` with fallback `~/.local/share/mediadig/run/daemon.json`) and authenticates to `http://127.0.0.1:<port>/v1/search` by piping the bearer header into `curl --noproxy '*' -K -` over stdin so no token appears in process arguments and no `jq` dependency is required.

```bash
noctalia msg plugins source add mediadig git https://github.com/tzavo/mediadig.git
noctalia msg plugins enable tzavo/mediadig
```

Type `/md <query>` in the launcher for up to 30 results, or type at least 3 characters in global search for up to 6 matches. See [mediadig/README.md](mediadig/README.md) for details.

## Development

```bash
# Sync environment (pick cuda, directml, or cpu)
uv sync --extra cuda --extra gui --group dev

# Run backend and platform tests (use -p no:pytest-qt on NixOS outside shell.nix)
uv run --no-sync pytest -p no:pytest-qt -v tests/ --ignore=tests/gui

# Run headless GUI tests (inside `nix-shell` on NixOS)
QT_QPA_PLATFORM=offscreen uv run --no-sync pytest -v tests/gui/
```

## License

MIT License.
