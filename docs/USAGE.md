# Using ARIA — Phase 2

```bash
python cli.py run
```

Starts the assistant and opens a chat page in your browser. The server binds to
`127.0.0.1` only and authenticates with a token generated for that run, so
nothing outside this machine can reach an assistant that can read your files and
run commands.

```bash
python cli.py chat      # the same thing in the terminal
python cli.py status    # what setup chose, without loading the model
```

## Keeping up with the machine

The index is built at setup, and the machine keeps moving afterwards. Two things
keep answers tied to the filesystem as it is now rather than as it was.

**Every start re-checks the index.** The walk compares each file's modification
time and size against what was recorded, so unchanged files are recognised
without being opened — a home directory of 5 500 files takes about 0.3 s to
confirm as current, and the embedding model is not even loaded. Only genuinely
new or edited files are read and re-embedded, which is the only part that costs
real time (about 13 s on that corpus, because adding anything rebuilds the BM25
postings and rewrites the vector matrix). You will see a line only when
something actually changed:

```
  Index updated — 3 files re-indexed, 1 gone.
```

**Every query re-checks what it is about to quote.** Files also change *during* a
session, after the index has been loaded into memory. Before excerpts reach the
model, the handful being used are checked against disk; one whose file has been
edited or deleted keeps its path and loses its text, and the model is told to
read the file instead of quoting the snapshot. This is the case worth caring
about — a missing file produces an honest "I could not find it", but a stale one
would produce last week's contents stated as fact.

A file created *mid-session* is still not in the index, and won't be found by
meaning until the next start. It is found immediately by `find_files`,
`search_text`, `list_dir` and `read_file`, which always hit the real filesystem,
and the model is told not to conclude a file is absent from retrieval alone.

## What to ask it

ARIA has three sources of truth, and it picks between them per question:

**Your files** — the index built during setup.
> *"Where did I write down the deployment steps?"*
> *"Which config file sets the DNS server?"*
> *"Summarise the notes in my Documents about the migration."*

**The live machine** — commands run at the moment you ask.
> *"Why is my fan running constantly?"*
> *"What's using all my disk space?"*
> *"Did anything fail to start at boot?"*
> *"What did apt install yesterday?"*

**The web** — when the answer depends on something specific and current.
> *"Is there a known bug with kernel 7.0 and this NVIDIA driver?"*
> *"What does this error from systemd-resolved mean?"*

And it can act:
> *"Free up space in my Downloads folder."*
> *"Create a systemd unit that runs this script at login."*
> *"Fix the permissions on this directory."*

## Approvals

Anything that changes the machine pauses and asks. In the browser you get a card
with the exact command; in the terminal, a `y/N` prompt.

```
  ⚠ approval needed — This changes something on the machine: `rm` is not a
    known read-only command.
    rm /tmp/old-build-artifacts.tar
  run it? [y/N]
```

Approval is per action and never remembered. Declining is not a failure — the
tool tells the model the user said no, and it explains what it wanted to do
instead of retrying.

Some things are refused outright, with the command printed so you can run it
yourself if you really mean to: wiping a filesystem, writing to a block device,
rewriting `/etc/passwd` or the boot configuration, deleting your home directory.
No approval prompt will offer those.

**Backups.** Every file ARIA overwrites or deletes through its own tools is
copied to `data/backups/<timestamp>/` first. A shell command you approve is not
covered by that — `rm` run through `run_shell` is a real `rm`.

## The tools

| tool | what it does | needs approval? |
|---|---|---|
| `retrieve` | search your indexed files | no |
| `read_file` | read any text file | no (credential files are refused) |
| `list_dir`, `find_files`, `search_text` | explore the filesystem | no |
| `system_report` | live state: memory, disk, services, logs, GPU, battery, network… | no |
| `run_shell` | run a command | read-only commands no; anything else yes |
| `run_code` | run Python | pure computation no; anything touching the system yes |
| `write_file`, `delete_file` | change files | yes, unless inside ARIA's workspace |
| `web_search`, `web_fetch` | look things up online | no |

`system_report` topics: `overview`, `cpu`, `memory`, `disk`, `gpu`, `network`,
`wifi`, `services`, `logs`, `boot-logs`, `packages`, `battery`, `temperature`,
`processes`, `startup`.

## The workspace

`workspace/` in the project directory is ARIA's scratch space: it writes there
without asking. Ask it to draft a script, work through data, or keep notes, and
that is where things land.

## Terminal commands

```
/status    model, device, index and enabled features
/tools     what is available this session
/reset     clear the conversation
/verbose   stream the raw reasoning tokens
/exit      quit           Ctrl-C  cancel the current answer
```

## The HTTP API

Everything the UI does is available directly, on `127.0.0.1` with the run's token:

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

Approvals arrive as an `approval_request` event on the stream and are answered
with a separate `/api/approve` call — which is why the turn runs on its own
thread and the answer can reach it while it waits.

## When it searches your files, and when it doesn't

Retrieval runs before the model sees the question, but not for every question.
It is skipped for anything about ARIA itself ("what is your name"), anything
about the conversation ("what did I just say"), and anything with no subject for
an index to match — "what is good and how is bad" is built entirely from common
words, and searching on it returns whatever happens to sit nearest in embedding
space, which the model will then dutifully answer from.

The alternative, letting retrieval run and discarding low-scoring results, was
measured against a real index and does not work: contentless queries topped out
at 0.44 while genuine questions scored as low as -1.04. There is no threshold
between them, so the decision is made from the query itself.

## Memory pressure

Before each turn ARIA checks free memory and escalates if it is short: trim the
conversation, evict the prefix cache, or refuse the turn and say so. It will not
swap the model to disk to keep going.

## Limits worth knowing

- The default model is 3B–7B class. It is good at finding and reporting facts
  about your machine and poor at long chains of reasoning. Treat its
  explanations as a starting point, and read the tool output it quotes.
- **It will sometimes get a detail wrong even with the right output in front of
  it** — misreading a column, calling a discrete GPU "integrated". The numbers
  in the tool output are the truth; the prose around them is a summary by a
  small model.
- ARIA compensates where it can: machine questions are answered from live state
  collected before the model runs, reports lead with the number that was asked
  for, and the loop corrects the model once per turn when it claims an action it
  never performed, refuses a file it never opened, or describes a command
  instead of running it. You will see those corrections in the trace as
  `nudge`.
- Long conversations lose the oldest turns first, to stay inside the context
  window. If an answer seems to have forgotten something, it has. When the
  prompt has to be trimmed you will see a `trimmed` line in the trace saying
  what was dropped.
- Web search uses key-free providers (DuckDuckGo, Mojeek, Stack Exchange,
  Wikipedia) and falls through them in order. If all of them are blocked on your
  network the tool says so rather than inventing an answer.
