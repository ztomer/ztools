# ZTools

High-performance native Rust local LLM tools for [Osaurus](https://osaurus.ai/).

ZTools provides standalone command-line tools for Twitter timeline summarization, family weekend planning, image renaming, and model evaluation benchmarks—running entirely locally on Apple Silicon.

Detailed architectural deep-dive is available in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Prerequisites

| Requirement | Notes |
|------------|-------|
| **[Osaurus](https://osaurus.ai/)** server | **Hard runtime dependency.** ZTools communicates with an Osaurus (or OpenAI-compatible) server at `http://localhost:1337`. Start it via `osaurus serve &` or the Osaurus macOS menu app. |
| **Rust toolchain** | Required when building from source (`cargo` / `rustc`). |
| Everything else | Installed by ztools itself on first use, at the pinned version in `rust/src/ztools/deps.rs` (Camoufox browser and its Python package, `bat`). `ztools deps` installs and lists them all; `ZTOOLS_SELF_HEAL=0` turns installing off. Homebrew and macOS's `fm` cannot be installed this way and are reported with the reason. |

---

## Installation (Homebrew)

```bash
# 1. Start Osaurus server (macOS 15+, Apple Silicon)
brew install --cask osaurus
osaurus serve &>/dev/null &

# 2. Install ZTools via Homebrew tap
brew tap ztomer/tap
brew install ztomer/tap/ztools
```

Installs native Rust binaries directly onto your `PATH`:

| Command | Alias | Description |
|---------|-------|-------------|
| `twitter` | `twitter-summarize` | Scrapes following timeline & generates executive summary |
| `weekend` | `weekend-plan` | Curates family weekend plans with weather & seasonal events |
| `rename_images` | `image-renamer` | Renames screenshots/photos using OCR and Vision LLMs |
| `oeval` | `model-eval` | Benchmarks local LLM performance & accuracy across 30 tasks |

### Local install door (`./install.sh`)

`brew install` is the released, network-verified path. To install the tree you
have checked out right now instead — a local build, no network, no tap — run:

```bash
./install.sh
```

Builds the Rust release and installs it (with the same subcommand aliases)
into `~/.local/bin`; `ZTOOLS_INSTALL_DIR=/elsewhere ./install.sh` targets a
custom dir. **One owner per path:** `$(brew --prefix)/bin` belongs to the tap
formula, and install.sh refuses it (a real file it once left there made
`brew reinstall` fail at `brew link`). **One owner per name:** when the tap's
ztools is installed, install.sh refuses (a copy in `~/.local/bin` would shadow
brew's silently) and names `brew upgrade ztools`; `./install.sh --dev-copy`
installs a deliberate dev copy and says it shadows brew. It needs
cargo and jq, and its platform gate is the shared library's (`house-lib`'s
`platform.sh`, found through `cargo metadata`). These two
are the only install doors; for an uninstalled dev build use
`cargo run --manifest-path rust/Cargo.toml -- <subcommand>`.
| `ztools` | — | Unified native binary dispatcher for all subcommands |

From a checkout, `bin/ab_test` is the smoke + parity harness over the *installed* binary (every subcommand answers, the Rust suite, the collect-parity comparator).

---

## The Tools

### 1. Twitter Summarizer (`twitter`)

```bash
twitter                  # Scrape live timeline & summarize (the only run that writes the store)
twitter --use-cache      # Summarize cached tweets from last run (to a scratch dir, not the store)
twitter --since 24h      # Fetch tweets from the last 24 hours
twitter --fetch-only     # Collect and cache tweets without summarizing
twitter --login          # Open browser window to sign in to x.com
twitter --debug          # Show browser window and verbose output
```

- **Session Discovery**: Reads authenticated `auth_token` and `ct0` from any **Firefox-family** profile — Zen, Firefox, LibreWolf or Waterfox (`rust/src/ztools/twitter/cookies.rs:89`). Chrome is not read: a Chrome-only user is told to run `twitter --login`, not silently downgraded (`rust/src/ztools/twitter/native.rs:382`).
- **Anti-Detect Headless Scraping**: Launches Camoufox to scroll the Following timeline and capture live GraphQL tweets.
- **Semantic Clustering**: Clusters related tweets via local embeddings before prompt synthesis to create structured topic categories.
  - **Named limit: Hebrew stays out of clustering.** The served embedding model (`potion-base-4M`) maps all Hebrew text to nearly one vector (unrelated Hebrew tweets score 0.96-0.99 against each other), so Hebrew tweets are kept out of the comparison and stay one tweet per cluster until a multilingual embedding model is served (`docs/MODEL_QUIRKS.md`, "Osaurus embeddings").
  - **Every server request is made under the GPU lock** (embeddings and the model roster as well as the summary chat), so a run cannot land in the middle of another session's measurement; the class is held by `rust/src/ztools/gpu_lock_callers_tests.rs`.
- **Quality Gate**: An answer with repeated bullets, more bullets than tweets, or bullets mostly lacking the `(@handle | timestamp)` citation is rejected and the next model in the chain is tried (`rust/src/ztools/twitter/quality.rs`). With `[fallback] on_device` set (shipped: `/usr/bin/fm`), `foundation` is answered on this Mac by Apple's `fm` without the Osaurus server, so a summary is still written, marked degraded, when the server is down; without it every model goes to that one server and the run exits 1 saying so.
- **Production vs scratch**: only a live fetch writes `~/Documents/twitter_summaries` (or `TWITTER_OUTPUT_DIR`), which the dashboard reads newest-first. `--json` and `--use-cache` runs write a fresh scratch directory and print where; `--md-out` still copies anywhere.

### 2. Weekend Planner (`weekend`)

```bash
weekend
weekend --location "Vaughan/Toronto"
weekend --md-out ~/Documents/weekend_plan.md
```

- **Family from config**: the children's ages are derived from the `[[children]]` birthdays in `conf/weekend.toml` on the plan's first day; there is no `--ages` flag to drift from them.
- **Long weekends**: the window runs Friday to Sunday, or to Monday when that Monday is a statutory holiday in `[location] province` (Ontario's table is in `rust/src/ztools/weekend/holidays.rs`).
- **Weather-Aware**: Fetches forecasts for the plan window from Open-Meteo REST API.
- **Dual-Source Scraping**: Scrapes seasonal festivals and activities through a three-engine search (DuckDuckGo, then Bing, then Brave); the plan states when a bot wall starved the corpus instead of calling the weekend quiet.
- **4-Phase LLM Pipeline**: Condenses weather → Extracts candidate snippets → Drafts itinerary → Structures validated JSON.
- **Rule Enforcement**: Drops unsourced rows, ensures in-window dates, and applies venue exclusions from `conf/weekend.toml`; drops rows that fit none of the children (read from the age field, the name and the description), listing-page titles posing as events or venues, and transient rows that only repeat a fixed venue. The configured model is used verbatim: one the server does not list is named in the plan, never substituted.

### 3. Image Renamer (`rename_images`)

```bash
rename_images ~/Desktop/screenshots
rename_images /path/to/photos --dry-run
rename_images /path/to/photos --vlm-model qwen3.8-27b-8bit
```

- **Prompt Injection Defense**: Wraps OCR text in `<<<BEGIN_UNTRUSTED_DOCUMENT` delimiters to prevent prompt hijacking.
- **Vision Fallback**: Uses OpenAI-compatible base64 data URIs for images lacking OCR text.
- **Sanitization**: Generates clean, descriptive snake_case filenames.

### 4. Model Evaluator (`oeval`)

```bash
oeval                    # Run full model benchmark
oeval --model qwen3.8-27b-8bit
```

**Tasks:** `weekend_transient` (the planner's own structure prompt), `summarize`, `filename`, `file_summary`, `taxes_anomalies`, `taxes_audit_readiness`, `taxes_synthesis`, `taxes_yoy_narrative`, `taxes_qa`, `taxes_slip_qa`, plus the mixed-signal, adversarial and vision variants — 29 in total; oeval prints the count it loaded.

- Evaluates models against 29 automated task suites (financial analysis, adversarial resistance, JSON extraction, entity grounding).
- Uses kernel-level GPU locking (`gpu_lock`) to synchronize access across concurrent tasks.

### 5. Model reference check (`ztools models refcheck`)

```bash
ztools models refcheck               # check, and repair a missing Osaurus reference
ztools models refcheck --no-repair   # check only, change nothing
```

Every model named in `osaurus config export` (`model_defaults.core_model` and
`compaction_model`, `default_agent.model`, `configurator.model`, `agents[].model`,
`automations[].model`) and in `[best_models]` must be installed (the export's
`models`, `~/MLXModels/<org>/<name>/config.json`, `osaurus list`), `null`,
`foundation`, or a model of an enabled cloud provider. A miss is an `ERROR` line
naming the exact path, e.g. `agents[Disk Audit].model = mlx-community/Qwen3.8-27B-8bit:
not installed`. An Osaurus reference is repointed to the best installed member of
its family (the Hugging Face `base_model` tag, cached in
`~/.local/state/ztools/models/families.json`, else the name stem; best = highest
think-slot score in `eval_history.json`, a cracked build wins a tie) through a
one-section document: `osaurus config plan` must show only that reference, then
`apply`, then a re-check. Never `--prune`, never the full export (it is not
re-appliable). Exit 0 clean, 3 found and repaired, 1 still wrong. `[best_models]`
errors are reported, not repaired.

### 6. Model scout (`ztools models scout`, propose-only)

```bash
ztools models scout                       # who could replace each slot's model
ztools models scout --record DIR          # the same, recording every feed into DIR
ztools models scout --fixtures DIR        # read a recorded DIR instead of the network
```

For each `[best_models]` incumbent it takes the Hugging Face `base_model` family
and every Osaurus catalog successor of a retired incumbent, then filters each
candidate: the publisher allowlist (`dealignai OsaurusAI mlx-community
lmstudio-community Jackrong google LiquidAI`; a re-upload of an allowlisted name is a
mirror and is dropped), a format Osaurus is shown to load (a `model_type` from the
installed Osaurus version's catalog source or an installed model; JANG, MLX affine,
mxfp8/mxfp4, OptiQ; GGUF, nvfp4, GPTQ and other foreign formats dropped), memory fit
(`weights + KV(32k) + 4 GiB <= 0.85 * gpu_budget`, Osaurus's `ram_feasibility` at
load), and disk (at least 15 GiB free after the download, one staged candidate). It
reads with plain unauthenticated GETs and never downloads, installs or switches a
model; the most it says is the ONE candidate it would stage. A feed that refuses
reads `unverified`, counted against the feeds asked. Exit 0 every feed answered, 3
some unverified.

---

## Testing & Quality Gates

The implementation is Rust — the only runtime. The Python reference tree was retired
2026-09-13 once every behaviour was either ported (with the Python verdicts frozen as
goldens) or explicitly retired in `docs/PORT_PARITY.md`. No `.venv`, no `uv`, no
interpreter on the product path; `tools/*.py` are dev gates.

### Rust

```bash
cd rust
cargo test                          # 813 `#[test]` attributes in the tree (739 under src/,
                                   # 74 under tests/, counted 2026-10-04). The runner's own
                                   # count is the authority: some sit behind cfg/feature gates,
                                   # so do not copy a number out of a doc.
cargo clippy --all-targets -- -D warnings
make coverage                       # the house coverage gate, floor 95% lines
```

Key suites:
- `tests/model_resolve_http.rs` — missing-model substitution over the wire (dead tag → roster → one retry, surfaced reason, quirk re-derivation)
- `tests/reasoning_retry.rs` — a REASONING overrun retries with a raised budget against a mock that only answers once it is raised
- `tests/transport_http.rs`, `tests/signals_prefill.rs` — wire format, stream guard, learned timeouts, capability recording
- `tests/validator_parity.rs`, `tests/weekend_parity.rs` — the Rust validators and corpus pipeline reproduce, byte for byte, the verdicts the Python implementation produced on its last run (frozen under `tests/fixtures/*/expected_python_*.json`)
- `src/ztools/eval/tasks_tests.rs`, `validators/mixed_text_tests.rs` — the eval task table and the mixed-signal scorers pinned to the Python table and verdicts
- `tests/gpu_lock_shell_parity.rs` — the Rust GPU lock and `tools/gpu_lock.sh` read each other's owner files

**Coverage**: floor **95% lines** (the house floor), measured **95.1%** under the honest line count (GOH.SPANFORGIVE) by the house gate (`coverage_gate.sh`, one lcov export per test target, merged — a plain `cargo llvm-cov` reads ~92% because it counts generic instantiations separately). The residual uncovered code is live-process spawning (`login_live`, `collect_tweets_live` — a real Camoufox browser), the model-eval run loop (it takes the machine-wide GPU lock and needs a live model server), environment-absent branches, and assertion panic-format arms. The floor may only move up; re-baselining requires a stated reason in the diff.

### Shell tooling (dev)

```bash
python3 -m pytest tools/tests -q     # tools/gpu_lock.sh, the bash half of the GPU lock
"$GOH_DIR/gates/py_staged.sh" --all .   # ruff check + format check, every tracked .py
```

`pyproject.toml` holds both configs: ruff at line-length 100, and pytest with
`testpaths = ["tools/tests"]`, the `sandboxed_server_script` marker registered, and
`filterwarnings = error::pytest.PytestUnknownMarkWarning` so an unregistered marker is
a failure rather than a warning nobody reads.

A test that drives `tools/osaurus_one.sh` — the script whose job is to stop and
SIGKILL the real 4-35GB server — must carry `pytest.mark.sandboxed_server_script`.
That marker is what switches on `tools/tests/conftest.py`'s `no_real_server_restart`
guard, which makes the sandbox checkable instead of assumed: `osaurus`/`pgrep`/`lsof`/
`curl` are shadowed by tripwires that must go unused, `mkdir` of the machine-wide GPU
lock is redirected into the test's `tmp_path`, and the real lock must come out
byte-identical. A test that forgets its stubs fails instead of reaching the machine.

**`ruff` IS a gate.** `.gatesrc`'s `GOH_CI_STEPS` runs goh's Python layer,
`py_staged.sh --all .` (ruff check and ruff format --check over every tracked .py), so
neither is on you any more. Read the list rather
than trusting this paragraph — it is `GOH_CI_STEPS` in `.gatesrc`, one line, and the
next section quotes where to find it.

### The gate is ONE list (`.gatesrc`)

`make ci`, the pre-push hook, GitHub Actions (`.github/workflows/ci.yml`) and
`tools/release.sh` all delegate to the same runner over the step list declared
once in `.gatesrc` (`GOH_CI_STEPS`), so none of them can be weaker than another.
Read the steps there, not here: a second copy of the list is how this one went
stale. In outline — the house Rust gate (fmt, clippy `-D warnings`, no
`#[allow]`), `cargo audit` and `cargo deny`, shell lint, the vendor clippy
ratchet, the structural gate, doctests, the tools pytest, coverage (every test
target, a 95% floor and per-file floors), ruff, the vendored crate's tests, and a
secrets scan.

- **Pre-commit** (`.githooks/`): `tools/gate.sh --staged`.
- **Pre-push**: the full gate on the commit being pushed, in a clean worktree.
- **CI**: the full gate on every push to `main` and every pull request, on
  Apple-silicon macOS.

Eval results live in `~/.config/ztools/` (`eval_results.csv`, `eval_history.json` and the raw-answer archive under `outputs/`); the learned per-model rates live in `~/.local/state/ztools/eval/eval_signals.json`, seeded on first run from the tracked, read-only `conf/eval_signals.json` (a run never writes the checkout). To track:

```bash
git add -f ~/.config/ztools/eval_results.json ~/.config/ztools/eval_history.json
```

---

## Release

```bash
tools/release.sh 3.1.0              # explicit version; --dry-run to see the plan
```

`tools/release.sh` holds only what is specific to this repo — syncing
`rust/Cargo.toml` (the one version source), the archive build, the
install-and-exercise check, the tap — and hands the sequencing to the house
release kit (`gates_of_heck/tools/release-kit/release.sh`): `make ci`, then a
build from `git archive HEAD` (the bytes the tap compiles — an untracked path
dependency fails here, not on the user's machine), then `./install.sh` plus a
check that the binary on PATH reports the version and `bin/ab_test` passes,
then the `CHANGELOG.md` stanza as the tag message (no stanza, no tag), push,
GitHub release, and the `ztomer/homebrew-tap` formula bump. Requires `gh`
authenticated.
