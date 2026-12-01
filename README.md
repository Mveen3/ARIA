# ARIA — Adaptive Resource Aware Inference Assistant

**A privacy-first local assistant that knows your machine.**

ARIA runs entirely on your own hardware. Inference is local: the model is a
GGUF file on your disk, executed in-process by llama.cpp. There is no
third-party cloud API, no API key and no account — your files, your live system
state and your conversations are never sent to an inference provider.

It reads your files, inspects live system state, runs commands and searches the
web — and asks before it changes anything.

Ask it *"why is my fan running at full speed?"*, *"where did I write the notes
about the deployment?"*, *"what did apt install yesterday?"* or *"fix the
permissions on this directory"*, and it goes and finds out rather than guessing.

---

## Contents

- [Requirements](#requirements)
- [Install](#install)
- [Quick start](#quick-start)
- [What to ask it](#what-to-ask-it)
- [Approvals and safety](#approvals-and-safety)
- [Tools](#tools)
- [Interfaces](#interfaces)
- [How it adapts to your hardware](#how-it-adapts-to-your-hardware)
- [What gets indexed](#what-gets-indexed)
- [Keeping up with a changing machine](#keeping-up-with-a-changing-machine)
- [Installing a GPU build](#installing-a-gpu-build)
- [Troubleshooting](#troubleshooting)
- [Privacy](#privacy)
- [Development](#development)

---

## Requirements

- Linux, Python 3.11 or 3.12, and [conda](https://docs.conda.io/)
- 8 GB of RAM is recommended. Small CPU-only configurations can use the XS tier when weights and context fit available RAM.
- A GPU is optional. ARIA uses one if a Vulkan or CUDA build of `llama.cpp` is
  installed. See [Installing a GPU build](#installing-a-gpu-build).
- Free disk for the selected model tiers, encoders and index. The 3B model alone takes about 1.8 GiB.

## Install

```bash
git clone https://github.com/Mveen3/ARIA
cd ARIA

conda activate ml
conda install numpy psutil pypdf pytest llama-cpp-python
```

Run from the checkout. If a package is unavailable in the default channel, try Conda Forge for that package. The same runtime dependencies are listed in `environment.yml`.

## Quick start

```bash
python cli.py setup     # once: profile, measure, download, index, tune
python cli.py run       # every day: opens the chat in your browser
```

That is the whole interface. Setup asks three questions as numbered menus, then
runs unattended for a few minutes.

```
  ARIA setup — this runs once and takes a few minutes.

  1/6  Hardware              ✓ 6C/12T · 15.5 GiB RAM · discrete GPU (4.0 GiB)
  2/6  Calibration           ✓ 28 GiB/s memory · 92% sustained/peak
  3/6  Resource plan         ✓ class C2 · model M (3B) · 8192 ctx · discrete GPU
  4/6  Model                 ✓ Qwen2.5-3B-Instruct-Q4_K_M — 64 tok/s decode
  5/6  Knowledge index       ✓ 5,520 files · 17,530 chunks from ~, /etc
  6/6  Self-tuning           ✓ enabled: reranking, hyde, multi_hop, code_execution, web_access, gpu_offload
```

Setup profiles installed hardware and measures local inference speed. Other workloads can affect the measurement. Each session checks available memory again before loading its models.

### The three questions

**1. What should ARIA be able to answer questions about?**

| option | what gets indexed | measured here |
|---|---|---|
| Home folder + system config *(recommended)* | `~` and `/etc` | 5,500 files, ~5 min |
| Documents, Desktop, Downloads, code projects | the folders you work in | ~1 min |
| Only this ARIA project folder | the repo itself | seconds |
| Custom | paths you type | depends |

**2. How should ARIA balance answer quality against speed?**

*Balanced* takes the largest model that runs comfortably. *Fastest replies*
prefers one that fits entirely on the fastest device. *Best answers* allows the
largest model memory permits, even if it replies more slowly. The answer is a
ceiling on the model tier, never a floor — a model that does not fit is still
stepped down from.

**3. Add the cross-encoder that sharpens file search?**

A 418 MB download that reads your query and each candidate chunk *together*
rather than comparing them independently. It makes "find the file where I wrote
about X" noticeably more accurate. Decline if you are short on disk.

## What to ask it

ARIA has three sources of truth and picks between them per question.

**Your files** — the index built during setup.
> *"Where did I write down the deployment steps?"*
> *"Which config file sets the DNS server?"*
> *"Summarise the notes in my Documents about the migration."*

**The live machine** — commands run at the moment you ask.
> *"Why is my fan running constantly?"*
> *"What's using all my disk space?"*
> *"Did anything fail to start at boot?"*

**Public research** starts automatically for recognized troubleshooting symptoms and public topics. For example, “Why is my laptop screen flickering?” starts a search for `flickering laptop screen`. ARIA checks display state locally while the lookup runs. The local model compares the returned excerpts with its own reasoning and includes the URLs it checked. On an outage or a weak match it can still answer from local knowledge.
> *"Is there a known bug with kernel 7.0 and this NVIDIA driver?"*
> *"What does this error from systemd-resolved mean?"*

And it can act:
> *"Free up space in my Downloads folder."*
> *"Create a systemd unit that runs this script at login."*

## Approvals and safety

ARIA is not sandboxed. It runs as you, with your permissions — that is what
makes it useful, and it is why the safety layer is strict. Every action is
classified before it runs:

| verdict | what happens | examples |
|---|---|---|
| **safe** | runs immediately | `ls`, `cat`, `journalctl`, `systemctl status`, pure Python |
| **confirm** | you see the exact command and approve it | `apt install`, `systemctl restart`, `rm ~/scratch`, any write outside the workspace, anything as root |
| **block** | refused; the command is printed for you to run yourself | `rm -rf /`, `mkfs`, `dd` to a disk, writes to `/boot` or `/etc/passwd`, `curl … \| sh` |

Automatic shell execution is limited to recognized diagnostic commands and argument forms. Other commands require approval. Privilege wrappers are unwrapped, so
`sudo rm -rf /usr/lib` is judged on the `rm`, not the `sudo`.

In the browser an approval appears as a card with the exact command; in the
terminal, a `y/N` prompt:

```
  ⚠ approval needed — This changes something on the machine: `rm` is not a
    known read-only command.
    rm /tmp/old-build-artifacts.tar
  run it? [y/N]
```

Approval is per action and never remembered. Declining is not a failure — the
tool reports the refusal and the model explains what it wanted to do instead of
retrying.

**Backups.** Every file ARIA overwrites or deletes *through its own tools* is
copied to `data/backups/<timestamp>/` first. A shell command you approve is not
covered — `rm` run through `run_shell` is a real `rm`.

**Credentials.** `~/.ssh`, `~/.gnupg`, `~/.aws/credentials`, `*.pem`, `.env` and
`/etc/shadow` are refused to the read tools and never indexed.

## Tools

| tool | what it does | needs approval? |
|---|---|---|
| `retrieve` | search your indexed files by meaning | no |
| `read_file` | read any text file | no (credential files are refused) |
| `list_dir`, `find_files`, `search_text` | explore the filesystem | no |
| `system_report` | live state: memory, disk, services, logs, GPU, battery, network… | no |
| `run_shell` | run a shell command | read-only no; anything else yes |
| `run_code` | run Python | pure computation no; anything touching the system yes |
| `write_file`, `delete_file` | change files | yes, unless inside ARIA's workspace |
| `web_search`, `web_fetch` | search public sources and read pages | automatic for recognized public terms, exact preview for additional searches or URLs |

`system_report` topics: `display`, `overview`, `cpu`, `memory`, `disk`, `gpu`, `network`,
`wifi`, `services`, `logs`, `boot-logs`, `packages`, `battery`, `temperature`,
`processes`, `startup`.

**The workspace.** `workspace/` in the project directory is ARIA's scratch space
— it writes there without asking. Ask it to draft a script or keep notes, and
that is where things land.

## Interfaces

```bash
python cli.py run       # browser chat (default)
python cli.py chat      # the same assistant in the terminal
python cli.py run --offline  # disable the web tools for the session
python cli.py status    # what setup chose, without loading the model
```

`run` binds to `127.0.0.1` only and authenticates with a token generated for
that run, so nothing outside this machine can reach an assistant that can read
your files and run commands.

**Terminal commands**

```
/status    model, device, index and enabled features
/tools     what is available this session
/reset     clear the conversation
/verbose   stream the raw reasoning tokens
/exit      quit           Ctrl-C  cancel the current answer
```

**HTTP API** — everything the UI does, on `127.0.0.1` with the run's token:

```bash
TOKEN=...   # printed when the server starts
curl -H "Authorization: Bearer $TOKEN" localhost:8765/api/status
curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
     -d '{"query":"how much disk is free?"}' localhost:8765/api/ask
```

| endpoint | method | purpose |
|---|---|---|
| `/api/status` | GET | model, device, index, features and their reasons |
| `/api/ask` | POST | one turn, complete answer |
| `/api/ask/stream` | POST | one turn as server-sent events |
| `/api/approve` | POST | `{"id": …, "approved": true}` — answers a pending approval |
| `/api/pending` | GET | approvals currently waiting |
| `/api/cancel` | POST | stop the turn in flight |
| `/api/reset` | POST | clear the conversation |

## How it adapts to your hardware

**It uses the fastest device you have.** ARIA asks the inference backend which
devices it actually registered, then prefers a discrete GPU, falls back to the
integrated one, and only then to the CPU. How many layers fit is arithmetic
against installed VRAM, not a guess.

**File search adapts independently from chat.** Query expansion uses a shorter token budget on slower hardware. The reranking shortlist scales with the available threads and encoder placement. When dense query encoding fails, the index can use BM25 keyword search. Multi-part questions with explicit clauses can still use multiple searches when model-based decomposition is disabled.

**It enables features it can afford.** Reranking, HyDE, multi-hop retrieval,
speculative decoding, code execution and web access are each resolved from the
resource they consume, then re-checked by benchmarking against the alternative.
`python cli.py status` prints every feature and the reason it is on or off:

```
  Capability class   C2
  Model              tier M · 8192 token context · 4 threads
  Running on         discrete GPU (all layers · 64 tok/s)
  Index              5,520 files · 17,530 chunks
  Features
    on   reranking            encoder budget fits alongside the model
    off  speculative_decoding draft + target exceed the generation budget
```

## What gets indexed

Code, documents, PDFs, notebooks, dotfiles and system configuration.

What is *not* indexed matters as much. Caches, `node_modules`, virtual
environments, build output, `.git`, browser profiles and editor extension trees
are pruned before they are walked; minified bundles and content-hashed assets
are recognised by shape; any single file contributes at most 80 chunks. On one
measured home directory that is the difference between 18,000 files and a
quarter of a million chunks, and 5,520 files and 17,530 chunks — twelve times faster
and a *better* index, because none of the discarded material could have answered
a question.

Browser profiles are worth calling out: Chrome and Firefox keep per-site storage
under `~/.config` and `~/.mozilla`, including LevelDB stores whose filenames
name every site you have visited. All of it is excluded.

## Keeping up with a changing machine

**Every start re-checks the index.** Each file's modification time and size are
compared against what was recorded, so unchanged files are never opened — 5,500
files confirm as current in about 0.3 s, without loading the embedding model.
Only new or edited files are re-embedded. You see a line only when something
changed:

```
  Index updated — 3 files re-indexed, 1 gone.
```

**Every query re-checks what it is about to quote.** Files also change *during* a
session. Before excerpts reach the model, the few being used are checked against
disk; one whose file has changed is re-read from disk rather than quoted from the
snapshot. A missing file produces an honest "I could not find it" — a stale one
would produce last week's contents stated as fact.

A file created *mid-session* is not searchable by meaning until the next start,
but `find_files`, `search_text`, `list_dir` and `read_file` always hit the real
filesystem and find it immediately.

## Installing a GPU build

Setup reports the device that the installed llama.cpp backend can use. On this Linux RTX 3050 system, the default Conda channel supplied `llama-cpp-python` 0.3.16 and the CUDA 12.4 build of `llama.cpp`. Both generation and the encoders use that runtime.

Run `conda list llama` in the active `ml` environment to inspect the build. If your NVIDIA driver supports CUDA and the solver selected a CPU build, request the CUDA variant available for your platform:

```bash
conda activate ml
conda install llama-cpp-python 'llama.cpp=*=cuda*'
python cli.py setup
```

AMD and Intel GPUs need a backend that exposes them, such as a Vulkan-enabled llama.cpp build compatible with the Python bindings. CPU inference is available when the installed backend exposes no usable accelerator. Run setup again after changing the backend so ARIA can measure the available devices.

## Troubleshooting

Run any command with `-v` to see the detail behind each stage.

**"This machine has a GPU … but the installed llama-cpp-python cannot use it."**
Check the installed backend variant and your GPU driver. See [Installing a GPU build](#installing-a-gpu-build).

**Setup picked a smaller model than expected.** `python cli.py status` shows the
measured decode rate and the reason. Setup steps down a tier when measured speed
misses the target — including time-to-first-token, since a model that decodes
acceptably but takes fifty seconds to start answering is unusable. Choosing
"Best answers" raises the ceiling to whatever RAM allows.

**Answers are slow and the GPU looks busy.** Check `nvidia-smi` while ARIA runs.
If used VRAM is near capacity, something else is taking the space ARIA planned
for. Vulkan does not fail in that situation — it spills to system memory, and
decode drops roughly tenfold while prefill stays fast. Re-run setup to re-size.

**Indexing is slow.** Check whether the embedder is on the GPU (`status` shows
the generation device; encoders follow it) and consider a narrower scope.

**Out of memory during a conversation.** ARIA trims the conversation, evicts
caches, or refuses the turn and says so. It will not swap the model to disk.

**Setup was interrupted.** Run it again; verified downloads and completed
indexing are reused.

### Limits worth knowing

- The model is 3B–7B class: good at finding and reporting facts about your
  machine, poor at long chains of reasoning. The numbers in tool output are the
  truth; the prose around them is a summary by a small model.
- Long conversations lose the oldest turns first to stay inside the context
  window. When the prompt is trimmed you will see a `trimmed` line in the trace.
- Web search uses key-free providers (DuckDuckGo, Bing RSS, Mojeek, Stack Exchange,
  Wikipedia). Definitions can use attributed summaries, and technical questions can use accepted Stack Exchange answers. Source relevance, model accuracy and provider availability still vary.

## Privacy

Privacy is the point of the project, not a setting in it. Everything runs
locally: the model, the index, the conversation. No third-party cloud API is
used for inference or embedding, so there is no provider that could log a
prompt, and nothing to configure wrongly.

Setup downloads model files from Hugging Face and verifies their pinned SHA-256 hashes. During an automatic lookup, a search provider sees a short query assembled from a fixed public vocabulary and the connection’s IP address. ARIA may open public result pages. File excerpts, diagnostic output and conversation history stay in local inference.

If the local model expresses uncertainty about a standalone public subject, ARIA can offer a search of the original question. For wider public topics or a model-proposed lookup, ARIA shows the exact search text or URL for approval. Use `--offline` with `run` or `chat` to disable the web tools. Shell commands and Python you explicitly approve still run with your account’s permissions, including its network access.

## Development

```bash
python -m pytest tests/ -q      # the test suite
python cli.py setup -v          # verbose setup
python -m benchmark.answer_quality         # local model, eight controlled evidence checks
python -m benchmark.answer_quality --live  # also search five public troubleshooting questions
```

The controlled check changes a numerical fact between paired source excerpts and checks the answer, units, and source link. The live check exercises display, Wi-Fi, audio, temperature, and camera questions using the configured model and current public search results. Its checks cover tool routing, an actionable first check, and specified unsafe recommendations. Both commands print the answers for human review.

Linux is the tested host. On Windows and macOS, diagnostics use portable system metrics and native commands where available. Shell execution requires Bash. Individual report availability depends on the OS and installed utilities.

Everything setup decides is written to `data/setup.json`. Set `ARIA_HOME` to
relocate `data/`.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design in depth.
