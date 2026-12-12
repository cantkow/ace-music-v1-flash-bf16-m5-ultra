# ACE-Music-V1-Flash on Apple Silicon (100% Native TensorFold Metal + Music Studio UI)

Native Apple Silicon Metal serving, CLI, and embedded **Music Studio** recipe for **[ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)** (`5d871e92`), running **100% natively in Zig + Metal** (`BobClawblaw/TensorFold` branch `feat/ace-music-v1-flash` @ `9c91e42dfe`) with **zero Python, PyTorch, or Node required** at inference time.

- **Live qualification report:** [ACE-Music-V1-Flash on Apple M5 Ultra (`recipe-harness` run `20261212-011213-ace-music`)](https://recipes.c21r.com/target/ace-music-v1-flash-m5/20261212-011213-ace-music/) (`3/3` tracks, peak `1.32x RT`, byte-exact repeat verified, Music Studio `/music` UI OK, `4/4` API refusals).
- **Embedded Music Studio Web UI (`GET /music`):** Served directly from the `tensorfold-native` binary with zero frontend build step. Includes style/genre presets, lyrics editor (`[Verse]` / `[Chorus]` / `[Bridge]` tags), BPM / Key / Time Signature / ABC score controls, sampler and seed controls, live stereo waveform player, per-stage timing breakdown, and a session Take History sidebar with instant replay and WAV downloads.
- **Full native Metal pipeline (~12.9 GB unified memory, ~4 s cold load):**
  - **Qwen3.5 Hybrid GDN/GQA LM** with `orthoinj` loop recurrence (`loop_depth = 1..3`, default `2`) and **DSpark speculative drafter** (`32/32` greedy-exact).
  - **24-Layer Bidirectional Flow-Matching DiT** with dual 1024-d causal text encoders, 16-slot refiner, and 15-step Adams-Bashforth 3 (`ab3`) or `euler` ODE sampling.
  - **EAR-VAE2 48 kHz Stereo Audio Decoder** (`ConvNeXt` + `SNAKE` activations + 4096-pt centered iSTFT) with multi-window streaming overlap-add for full-length songs up to 600 s.
  - **Metal 4 NAX + M1-M4 fallback:** Uses M5 NAX tensor units automatically on Apple M5 and falls back cleanly to simdgroup matrix kernels on M1-M4 Macs.
- **Unmodified weights:** Loads the official Hugging Face checkpoint directory directly with no conversion or requantization.

---

## Quick Start (Zero PyTorch Needed)

Needs an Apple Silicon Mac (24 GB+ unified memory recommended; ~13.6 GB disk for weights, ~12.9 GB active unified memory while serving), `git`, `hf` (`huggingface_hub` CLI), [Zig 0.17.0](https://ziglang.org/download/), and Python 3.11+ (standard library only for the convenience launcher).

```bash
git clone https://github.com/BobClawblaw/ace-music-v1-flash-bf16-m5-ultra.git
cd ace-music-v1-flash-bf16-m5-ultra

# 1. Download ACE-Music-V1-Flash at the pinned revision (~13.6 GB)
hf download ACE-Music/ACE-Music-V1-Flash \
  --revision 5d871e92f030e22ff9f2f8b1c61c78ffc7de6549 \
  --local-dir ~/models/ACE-Music-V1-Flash

# 2. Optional: customize paths, Zig path, or host/port in local.toml (gitignored)
cp local.example.toml local.toml
python3 -m mac validate

# 3. Build native ace-music-generate and tensorfold-native (ReleaseFast)
python3 -m mac build

# 4. Start the resident server on 0.0.0.0:8888 and open Music Studio
python3 -m mac up
python3 -m mac studio
```

Once `python3 -m mac up` prints `ready`, Music Studio is live at:

- **Local Mac:** `http://127.0.0.1:8888/music`
- **Same LAN (phone, iPad, or another computer):** `http://<your-mac-lan-ip>:8888/music`

---

## Running Music Studio (`/music`)

Music Studio is compiled directly into `tensorfold-native` (`zig/src/server/music_ui.html`). There is no separate frontend server, npm install, or port to configure.

### Starting and Stopping the Server

Using the recipe launcher:

```bash
# Start in the background on 0.0.0.0:8888 (waits until /health is ready)
python3 -m mac up

# Open Music Studio in your default browser (use --up to auto-start if stopped)
python3 -m mac studio
python3 -m mac studio --up

# Check pins, binary paths, live server status, and Studio URL
python3 -m mac status

# View recent generation timings and server logs
python3 -m mac logs -n 40

# Stop the background server
python3 -m mac down
```

Or run `tensorfold-native` directly without the Python launcher:

```bash
./zig-out/native/bin/tensorfold-native serve ~/models/ACE-Music-V1-Flash \
  --name ACE-Music-V1-Flash \
  --host 0.0.0.0 \
  --port 8888 \
  --no-update-check
```

### Keeping Music Studio Always On (`launchd`)

To run Music Studio automatically at login as a macOS LaunchAgent:

```bash
python3 -m mac launchd --host 0.0.0.0 --port 8888
```

This writes `com.tensorfold.ace-music-v1-flash.plist` under `~/.cache/ace-music-v1-flash/` and prints the exact `launchctl bootstrap` command to install it.

### Using the Studio Interface

1. **Choose a Preset or Write a Caption:** Click one of the built-in quick presets (Synthpop, Lo-Fi Piano, Cinematic Orchestral, Acoustic Indie, Ambient Pad) or type your own style, instrumentation, mood, and vocal description in **Style / Caption**.
2. **Add Optional Lyrics:** Enter lyrics in **Lyrics** using section tags such as `[Verse]`, `[Chorus]`, `[Bridge]`, and `[Outro]`. Leave blank for pure instrumental tracks.
3. **Set Duration and Musical Controls:**
   - **Duration:** Choose `15s`, `30s`, `45s`, `60s`, custom seconds (`5..600`), or leave on `Auto` to let the LM choose the song length.
   - **BPM / Key / Time Signature:** Leave blank to let ACE-Music pick automatically, or lock specific values (for example `120`, `F major`, `4/4`).
   - **ABC Score Planner (`abc`):** Enable for structured melodic/harmonic score planning before acoustic token generation (especially effective for orchestral and melodic compositions).
4. **Fine-Tune Engine Options (Advanced):**
   - **Steps:** Default `15` (range `1..100`).
   - **Sampler:** `ab3` (default, 3rd-order Adams-Bashforth) or `euler`.
   - **Loop Depth:** `2` (default; `1` is fastest, `3` adds one extra `orthoinj` loop pass).
   - **Seed:** Deterministic integer seed (re-running with the same prompt, controls, and seed produces a byte-identical WAV).
   - **Streaming Decode:** Enabled by default so tracks over 30 s decode cleanly in overlapping windows.
   - **DSpark Drafter:** Enabled by default for lossless speculative LM acceleration.
   - **Audio Format:** `wav` (16-bit PCM), `wav24` (24-bit PCM), or `wav32f` (32-bit float WAV).
5. **Generate, Audition, and Download:** Click **Generate Track** (or press `Cmd+Enter`). When complete, the player renders a stereo waveform scrubber with play/pause, shows the generated BPM, musical key, duration, and `LM / DiT / Decoder` timings, and saves the take in the **Session Takes** list for side-by-side comparison and one-click `.wav` download.

### LAN Access and Optional API Key

The server binds `0.0.0.0:8888` by default so you can open `http://<mac-ip>:8888/music` from other devices on your local network. If you set `api_key_file` in `local.toml` (or pass `--api-key-file`), `POST /v1/audio/music` requires `Authorization: Bearer <key>` while `GET /music` and `GET /health` remain accessible; enter your API key in the Studio header bar when prompted.

---

## HTTP API (`POST /v1/audio/music`)

When running, `tensorfold-native serve` exposes:

- `GET /music` - embedded Music Studio HTML UI
- `GET /health` - liveness probe
- `GET /v1/models` - advertises `capabilities.music = true` and `music` metadata (`48000` Hz, `2` channels, `max_duration_seconds: 600`, `default_steps: 15`, `default_loop_depth: 2`, `has_drafter: true`)
- `GET /v1/memory` - unified memory footprint telemetry
- `POST /v1/audio/music` - synchronous stereo 48 kHz audio generation

### Request Fields (`POST /v1/audio/music`)

| Field | Type | Default | Description |
|---|---|---|---|
| `caption` (or `prompt`) | string | required | Style, genre, instruments, mood, and vocal description (1..8192 bytes) |
| `lyrics` | string | `""` | Optional lyrics with `[Verse]` / `[Chorus]` / `[Bridge]` section tags (up to 32 KiB) |
| `duration` (or `duration_s`) | number or null | `null` (auto) | Target duration in seconds (`> 0` and `<= 600`) |
| `bpm` | number or string | auto | Optional tempo lock (e.g. `96` or `"120"`) |
| `keyscale` | string | auto | Optional key and mode (e.g. `"D minor"`, `"F major"`) |
| `timesignature` | string | auto | Optional meter (e.g. `"4/4"`, `"3/4"`) |
| `abc` (or `use_abc`) | boolean | `false` | Enable ABC musical score planning |
| `score` | string | `null` | Optional user-supplied ABC score string |
| `seed` | integer >= 0 | `42` | Deterministic generation seed |
| `steps` | integer `1..100` | `15` | DiT flow-matching steps |
| `sampler` | `"ab3"` or `"euler"` | `"ab3"` | Flow ODE integrator |
| `loop_depth` | integer `1..3` | `2` | LM `orthoinj` loop recurrence depth |
| `streaming` | boolean | `true` | Multi-window overlap-add DiT + EAR-VAE2 decoding |
| `draft` (or `use_drafter`) | boolean | `true` | Use DSpark speculative drafter during LM generation |
| `response_format` | string | `"wav"` | `"wav"` (16-bit), `"wav24"`, `"wav32f"`, or `"pcm"` |

### Response Headers

Every `200 OK` audio response includes metadata headers:

- `X-AceMusic-Seed`: seed used
- `X-AceMusic-Frames`: number of 25 Hz acoustic frames generated
- `X-AceMusic-Duration`: rendered duration in seconds
- `X-AceMusic-Timing`: `LM / DiT / Decoder` stage seconds
- `X-AceMusic-Bpm`: generated or locked BPM
- `X-AceMusic-Keyscale`: generated or locked key/scale

### `curl` Examples

Generate a 15-second lo-fi instrumental WAV:

```bash
curl -sS -D - http://127.0.0.1:8888/v1/audio/music \
  -H "Content-Type: application/json" \
  -d '{
    "caption": "warm Rhodes electric piano and brushed drums, mellow midnight lo-fi groove",
    "duration": 15,
    "bpm": 96,
    "keyscale": "D minor",
    "seed": 7
  }' \
  -o lofi_15s.wav
```

Generate a 30-second synthpop track with vocals and lyrics:

```bash
curl -sS http://127.0.0.1:8888/v1/audio/music \
  -H "Content-Type: application/json" \
  -d '{
    "caption": "upbeat indie synthpop with shimmering pads, bright guitar arpeggios, crisp drums, and warm female vocals",
    "lyrics": "[Verse]\nCity lights flicker on the rain\nChasing echoes down the midnight train\n[Chorus]\nHold on tight we are flying tonight",
    "duration": 30,
    "bpm": 120,
    "keyscale": "F major",
    "seed": 42
  }' \
  -o synthpop_30s.wav
```

---

## Standalone CLI (`ace-music-generate`)

You can also generate WAV files one-off from the terminal without running the HTTP server:

```bash
# Via the recipe launcher
python3 -m mac generate "warm Rhodes electric piano and brushed drums" \
  --duration 30 --bpm 96 --keyscale "D minor" --seed 42 -o lofi_30s.wav

# Multi-window streaming track with ABC score planning and lyrics
python3 -m mac generate "cinematic orchestral score with sweeping strings and soft piano" \
  --duration 40 --abc --seed 19 -o cinematic_40s.wav
```

Or invoke the native binary directly:

```bash
./zig-out/bin/ace-music-generate \
  --model ~/models/ACE-Music-V1-Flash \
  --caption "upbeat indie synthpop with shimmering pads and warm bass" \
  --duration 30 --steps 15 --sampler ab3 --seed 42 -o synthpop.wav
```

---

## PyTorch Numerical Parity & Measured Performance

Verified on **1x Apple M5 Ultra (256 GB), macOS**, comparing the native Metal engine against the publisher's reference PyTorch implementation on the exact same BF16/FP32 checkpoint (`ACE-Music/ACE-Music-V1-Flash` @ `5d871e92`):

### Stage-by-Stage PyTorch Parity

| Stage | Metric vs PyTorch Reference | Result |
|---|---|---|
| Qwen3.5 Hybrid GDN/GQA LM + `orthoinj` loop (`depth=2`, 32 visits) | Cosine similarity / SNR | `cos = 0.999766`, `SNR = 33.17 dB`, identical top-5 tokens `[248068, 248046, 27, 198, 55]` |
| DSpark speculative drafter (`--check-draft-exact`) | Greedy token match | `32/32` identical |
| 24-layer Bidirectional DiT + dual text encoders + 16-slot refiner (15-step AB3) | Cosine similarity / SNR | `cos = 0.999945`, `SNR = 39.58 dB` |
| EAR-VAE2 Audio Decoder + 4096-pt centered iSTFT | Cosine similarity / SNR | `cos = 1.000000`, `SNR = 97.49 dB` (RMS `0.10928` vs `0.10928`, peak `0.83792` vs `0.83792`) |
| Determinism (repeated seed) | Byte equality | Byte-identical WAV output across runs |

### Measured Latency & Memory (1x Apple M5 Ultra, Engine `9c91e42dfe`)

Verified via `recipe-harness` run [`20261212-011213-ace-music`](https://recipes.c21r.com/target/ace-music-v1-flash-m5/20261212-011213-ace-music/) (`ReleaseFast`, `5 s` cold load, `~12.9 GiB` active unified memory / `13.6 GiB` peak):

| Case | Audio | Wall | LM / DiT / Decoder | Speed | Stereo RMS (L / R) | Repeat |
|---|---:|---:|---|---:|---|---|
| `lofi-15s` (96 BPM, D minor) | `15.00 s` | `13.22 s` | `9.1 s / 2.3 s / 1.8 s` | `1.13x RT` | `0.149 / 0.150` | byte-identical |
| `vocal-30s` (lyrics, 120 BPM, F major) | `29.76 s` | `22.54 s` | `15.2 s / 3.6 s / 3.7 s` | `1.32x RT` | `0.133 / 0.136` | - |
| `abc-stream-40s` (ABC + streaming, 143 BPM, G minor) | `40.00 s` | `42.35 s` | `26.8 s / 8.1 s / 7.4 s` | `0.94x RT` | `0.113 / 0.120` | - |

Additional gate checks: `GET /music` Music Studio UI (`200 OK`, `28,718` bytes HTML) and `4/4` invalid-parameter API refusals (`empty-caption`, `bad-sampler`, `bad-duration`, `bad-loop-depth`).

---

## Pinned Versions & Configuration

All defaults live in [recipe.toml](recipe.toml). Copy [local.example.toml](local.example.toml) to `local.toml` (git-ignored) to override paths or ports for your Mac, or pass uppercase environment variables (for example `PORT=8888 python3 -m mac up`).

| Component | Pin |
|---|---|
| Model checkpoint | [`ACE-Music/ACE-Music-V1-Flash`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) @ `5d871e92f030e22ff9f2f8b1c61c78ffc7de6549` |
| Engine repository | [`BobClawblaw/TensorFold`](https://github.com/BobClawblaw/TensorFold/tree/feat/ace-music-v1-flash) branch `feat/ace-music-v1-flash` @ `9c91e42dfef1fec755880519b13ce0240deb3f65` |
| Compiler | Zig `0.17.0` (`-Doptimize=ReleaseFast -Dcpu=apple_m1`) |
| Default endpoint | `http://0.0.0.0:8888` (`GET /music`, `POST /v1/audio/music`) |

## License

Recipe scripts and documentation are MIT licensed ([LICENSE](LICENSE)). The model weights remain governed by the upstream license on [`ACE-Music/ACE-Music-V1-Flash`](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash).
