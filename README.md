# ARIA — a local assistant that knows your machine

ARIA is a Copilot for your Linux laptop. It runs entirely on your own hardware,
reads your files, inspects live system state, runs commands and searches the web
— and asks before it changes anything.

Ask it *"why is my fan running at full speed?"*, *"where did I write the notes
about the deployment?"*, *"what changed in my apt history yesterday?"*, or
*"fix the permissions on this directory"*, and it will go and find out rather
than guess.

## Two commands

```bash
python cli.py setup     # once: profile, measure, download, index, tune
python cli.py run       # every day: opens the chat in your browser
```

That is the whole interface. Setup asks three questions as numbered menus and
then runs unattended for a few minutes. `run` starts a loopback web server and
opens a chat page.

```
  ARIA setup — this runs once and takes a few minutes.
  Please leave the laptop otherwise idle: setup measures how fast
  this machine really is, and other work would skew the result.

  1/6  Hardware              ✓ AMD Ryzen 7 7445HS · 6C/12T · 14.4 GiB RAM · dGPU RTX 3050 (4.0 GiB)
  2/6  Calibration           ✓ 28 GiB/s memory · 92% sustained/peak
  3/6  Resource plan         ✓ class C2 · model M (3.5B) · 4096 ctx · NVIDIA GeForce RTX 3050
  4/6  Model                 ✓ Qwen2.5-3B-Instruct-Q4_K_M on RTX 3050 — 61 tok/s decode
  5/6  Knowledge index       ✓ 5,520 files · 18,028 chunks from ~, /etc
  6/6  Self-tuning           ✓ enabled: reranking, hyde, multi_hop, code_execution, web_access, gpu_offload
```

## What it does with your machine

**It uses the fastest hardware you have.** ARIA asks the inference backend which
devices it actually registered, prefers a discrete GPU, falls back to the
integrated one, and only then to the CPU. How many layers fit is arithmetic
against real free VRAM, not a guess. On the development machine that is the
difference between 12 tok/s and 61 tok/s.

**It turns features on by default.** Reranking, HyDE, multi-hop retrieval,
speculative decoding, code execution and web access are enabled whenever the
machine can afford them — decided from measured throughput and the actual memory
budget, then re-checked by benchmarking each one against its alternative. Run
`python cli.py status` to see every feature and the reason it is on or off.

**It indexes what you point it at.** Code, documents, PDFs, notebooks, dotfiles
and system configuration — with caches, build output, virtual environments,
browser state and editor extension bundles pruned before they are ever walked,
because indexing somebody else's minified JavaScript is slow *and* makes your
search results worse. Credential files are never read or indexed.

## Safety

ARIA is not sandboxed. It runs as you, on your machine, with your permissions —
that is what makes it useful, and it is why the safety layer is strict:

| verdict | what happens | examples |
|---|---|---|
| **safe** | runs immediately | `ls`, `cat`, `journalctl`, `systemctl status`, pure Python |
| **confirm** | you see the exact command and approve it | `apt install`, `systemctl restart`, `rm ~/scratch`, any write outside the workspace, anything as root |
| **block** | refused; the command is printed for you to run yourself | `rm -rf /`, `mkfs`, `dd` to a disk, writes to `/boot` or `/etc/passwd`, `curl … \| sh` |

A command is only classified *safe* if every program in it is on the read-only
allowlist — anything unrecognised asks first. Privilege wrappers are unwrapped,
so `sudo rm -rf /usr/lib` is judged on the `rm`, not on the `sudo`. Every
overwrite and delete through ARIA's own tools is copied to `data/backups/` first.

## Install

```bash
git clone https://github.com/Mveen3/ARIA
cd aria

conda env create -f environment.yml
conda activate aria
pip install -e .

python cli.py setup
python cli.py run
```

Requires Python 3.10+ and a machine with at least 4 cores and 8 GB of RAM. A GPU
is optional; ARIA uses one if a Vulkan or CUDA build of llama.cpp is installed.

## Other commands

```bash
python cli.py status    # what setup chose, and why each feature is on or off
python cli.py chat      # the same assistant in the terminal
python -m pytest tests/ # the test suite
```

## Documentation

- [docs/SETUP.md](docs/SETUP.md) — what each setup stage does and what it decides
- [docs/USAGE.md](docs/USAGE.md) — using the assistant, the tools, approvals
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — how it is built and why

## Privacy

Everything runs locally: the model, the index, the conversation. Two things
leave the machine, both only when you ask for them: model downloads during setup
(from Hugging Face, verified against pinned SHA-256 hashes), and web searches
when the assistant looks something up. A search sends the query and nothing else
— no file contents, no conversation history.

## License

TBD.
