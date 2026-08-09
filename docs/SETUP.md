# Setup — Phase 1

```bash
python cli.py setup
```

One command, run once. It profiles the machine, measures it under load, decides
what it can run, downloads exactly that, indexes your files, and benchmarks each
optional feature against its alternative. Everything it decides is written to
`data/setup.json`, which is why starting ARIA afterwards takes seconds.

**You can keep using the laptop.** Every capacity decision — which model, how
long a context, which device, whether the encoders share the GPU — comes from
*installed* hardware: total RAM, total VRAM, core count. Those are constants.
Free RAM and free VRAM are readings taken while you happened to have a browser
open, and sizing from them made setup non-reproducible and, worse, produced
configurations that fit at setup time and overflowed an hour later.

Measurement is still more accurate on a quiet machine, so setup takes the best
of several timed runs rather than a single sample — interference can only make a
run slower, never faster.

## The three questions

They are asked up front, as numbered menus, so that the rest of the run needs no
attention. Press Enter to take the recommendation.

**1. What should ARIA be able to answer questions about?**

| option | what gets indexed | measured here |
|---|---|---|
| Home folder + system config *(recommended)* | `~` and `/etc` | 5 500 files, ~5 min |
| Documents, Desktop, Downloads, code projects | the folders you work in | ~1 min |
| Only this ARIA project folder | the repo itself | seconds |
| Custom | paths you type | depends |

What is *not* indexed matters as much as what is. Caches, `node_modules`,
virtual environments, build output, `.git`, browser profiles and editor
extension trees are pruned before they are walked; minified bundles and
content-hashed assets are recognised and skipped by shape; a single file
contributes at most 80 chunks. On the development machine that took the home
directory from 18 000 files and a quarter of a million chunks — nearly all of it
somebody else's bundled JavaScript and browser state — down to 5 500 files and
17 500 chunks, which is both twelve times faster and a *better* index, because
none of the discarded material could ever have answered a question.

Browser profiles are worth calling out. Chrome and Firefox keep per-site storage
under `~/.config` and `~/.mozilla`, and it is neither useful nor something you
would want searchable: extension manifests, a password-strength wordlist, and
LevelDB stores whose filenames name every site you have visited. All of it is
excluded.

Credential files (`~/.ssh`, `~/.aws/credentials`, `*.pem`, `.env`) are never
read or indexed.

**2. How should ARIA balance answer quality against speed?**

*Balanced* takes the largest model that runs comfortably here. *Fastest replies*
prefers one that fits entirely on the fastest device. *Best answers* allows the
largest model memory permits even if it replies more slowly. The answer becomes
a ceiling on the model tier, never a floor: a model that does not fit is still
stepped down from.

**3. Add the cross-encoder that sharpens file search?**

A 418 MB download that reads your query and each candidate chunk *together*
rather than comparing them independently. It makes "find the file where I wrote
about X" noticeably more accurate. Say no if you are short on disk.

## The six stages

### 1 · Hardware

Detects CPU, memory, disk and thermal sensors, then asks the inference backend
which compute devices it actually registered and how much memory each has free
*right now*. That second question is the one that matters: a GPU that exists but
that no installed backend can drive is not a GPU you can use, and free VRAM
decides how much of a model fits.

The capability class comes from this stage: RAM on one axis, compute units
(physical cores plus a credit for a usable GPU) on the other.

### 2 · Calibration

Measures sustained memory bandwidth and all-core compute under a ~30 second
load, watching for thermal throttling. This is the stage that pegs your CPU and
spins the fans. It produces the sustained-versus-peak ratio, which is what keeps
ARIA from planning against a burst speed the laptop can hold for ten seconds.

### 3 · Resource plan

Resolves the memory budget as fractions of total RAM, then picks the model tier,
context length, device and encoder placement — the last four together, because
on a card with a few gigabytes they are the same decision. Your speed/quality
answer chooses between:

| answer | tier chosen |
|---|---|
| Fastest, Balanced | the largest that fits **entirely** on the fastest device |
| Best answers | the largest the RAM budget allows, even if it must be split across GPU and CPU — subject to the speed check in stage 4 |

On the development laptop (RTX 3050, 4 GiB) balanced resolves to the 3B model
fully on the GPU with an 8192-token context, using about 2.8 GiB and leaving the
rest of the card to the desktop.

### 4 · Model

Downloads the model for the chosen tier, verifies it against a pinned SHA-256
hash, loads it on the selected device and measures real decode and prefill —
best of several runs.

The measurement then does two things. It re-estimates every *other* tier (decode
is bandwidth-bound, so one real number fixes the device's effective bandwidth
and the rest follow by size), and it verifies the choice — on **both** halves of
the latency you feel:

- decode rate, against the class target (a low bar for "best answers", since you
  already accepted a slower reply); and
- time to first token, which is what a low prefill rate costs you. A 7B model
  split across GPU and CPU measured 8 tok/s decode — acceptable — with 78 tok/s
  prefill, meaning about fifty seconds of silence before every answer began.
  That is not a slow assistant, it is an unusable one.

Failing either, setup steps down a tier and measures again. On this laptop
"Best answers" therefore plans the 7B, measures it, and ships the 3B, which is
the honest outcome.

### 5 · Knowledge index

Extracts, chunks and embeds everything in scope. Code is split on function and
class boundaries; prose by sentence windows with overlap. Embedding runs on the
same GPU as generation, which is the difference between minutes and an hour on a
large home directory.

Re-running setup re-indexes incrementally: unchanged files keep their existing
vectors, and only new or edited ones are re-embedded. So does every `run` —
the index is re-checked against the filesystem at each start, which is what
keeps it from drifting away from the machine between setups. See
[USAGE.md](USAGE.md) for what that costs and what it does not cover.

The **Prefix-KV cache is left off when generation runs on a GPU.** It exists to
avoid re-running the transformer over the stable prefix, which is worth doing
when prefill is slow. On this RTX 3050 it is not: restoring a cached
1139-token prefix took 523 ms against 486 ms to recompute it, and saving one cost
a further 722 ms. Worse, llama.cpp's state save allocates a buffer for the whole
context window — 302 MiB at 8192 tokens — and copies it twice more, so ten chat
turns took resident memory from 1.1 GiB to 6.2 GiB and never gave it back. That
is what made ARIA segfault after a handful of messages on a 16 GiB laptop. With
the cache off, the same ten turns hold flat at 2.2 GiB. CPU-bound machines, where
the trade genuinely favours caching, still get it.

### 6 · Self-tuning

Benchmarks each optional feature on this machine and keeps only the winners:
speculative decoding against plain decoding, HyDE and multi-hop against plain
retrieval, and the GPU against the CPU. A feature has to win by at least 5% to
stay on. If the GPU loses — which happens on machines with a weak integrated GPU
and many fast cores — the CPU is recorded as the generation device.

## What it writes

```
data/
├── setup.json                  every decision, with the reasons
├── models/                     the GGUF files, hash-verified
├── index/machine/              chunks, dense vectors, BM25 postings,
│                               fingerprints and per-file mtime/size
├── calibration/<host>.json     measurements for this hardware
├── tuning/<host>.json          the benchmark verdicts
├── plans/provisioning_plan.json  the pinned index parameters
└── backups/                    copies of anything ARIA overwrote or deleted
```

Set `ARIA_HOME` to put all of that somewhere else.

## Re-running it

Safe at any time, and cheap: verified downloads are reused, indexing is
incremental. Re-run setup when you change hardware, want a different index
scope, or want ARIA to re-measure after installing a different llama.cpp build.

If setup is interrupted, run it again — it picks up from the artifacts already
on disk.

## When something goes wrong

`python cli.py setup -v` prints the detail behind every stage: the devices found,
the reason a device was rejected, each feature's benchmark verdict.

**"No GPU is visible to the inference backend."** The installed llama-cpp-python
is a CPU-only wheel. Install a Vulkan or CUDA build to use your GPU;
`environment.yml` documents how.

**Setup picked a smaller model than expected.** Check `python cli.py status` for
the measured decode rate and the device note. Setup steps down a tier when the
measured speed misses the target, and the reason is recorded there. Choosing
"Best answers" at the model question raises the ceiling to whatever RAM allows.

**Answers are slow and the GPU looks busy.** Check `nvidia-smi` while ARIA is
running: if used VRAM is close to the card's capacity, something else on the
desktop is taking the space ARIA planned for. Vulkan does not fail in that
situation, it spills to system memory, and decode drops roughly tenfold while
prefill stays fast. Re-running setup re-measures and re-sizes.

**Indexing is slow.** Check whether the embedder is on the GPU (`status` shows
the generation device; encoders follow it) and consider a narrower scope.
