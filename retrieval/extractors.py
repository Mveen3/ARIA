"""Format-appropriate text extraction and file discovery.

Extract text with format-appropriate extractors; code files retain their
language as structural metadata so the chunker can split on functions and
classes rather than on line counts.

**Scope changed with the product.** Indexing one project directory is a
different problem from indexing a machine: a home directory contains hundreds of
thousands of files, most of them caches, virtual environments, browser profiles
and build output that are worthless as context and expensive to read. Discovery
therefore:

  * walks with :func:`os.walk` and prunes directories *before* descending, so a
    ``node_modules`` with 40 000 files costs one comparison rather than 40 000;
  * never follows symlinks, which is what stops a self-referential link from
    turning the walk into an infinite one;
  * skips anything above a size cap, because a 200 MB log or a minified bundle
    produces thousands of chunks that answer nothing;
  * reads the config files that make a machine *this* machine — dotfiles,
    ``.conf``, ``.service``, ``.desktop`` — since those are exactly what the user
    asks about when something breaks.

Binary formats (images, video, archives, executables) are never opened.
"""

from __future__ import annotations

from runtime.privacy import is_secret_path

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

# Code extensions → language label (retained as structural metadata).
CODE_LANGUAGES: dict[str, str] = {
    ".py": "python", ".pyi": "python", ".ipynb": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".rs": "rust", ".go": "go", ".java": "java", ".kt": "kotlin",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp", ".cxx": "cpp",
    ".rb": "ruby", ".php": "php", ".swift": "swift", ".scala": "scala",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell", ".fish": "shell",
    ".ps1": "powershell", ".bat": "batch",
    ".sql": "sql", ".lua": "lua", ".r": "r", ".jl": "julia", ".pl": "perl",
    ".vim": "vimscript", ".el": "elisp", ".hs": "haskell", ".ml": "ocaml",
    ".toml": "toml", ".yaml": "yaml", ".yml": "yaml", ".json": "json",
    ".xml": "xml", ".html": "html", ".htm": "html", ".css": "css", ".scss": "css",
    ".tf": "terraform", ".gradle": "gradle", ".cmake": "cmake", ".mk": "make",
}

PROSE_EXTENSIONS = {".md", ".markdown", ".txt", ".rst", ".text", ".org", ".tex",
                    ".csv", ".tsv", ".log"}
PDF_EXTENSIONS = {".pdf"}

# System and user configuration, where the answers to "why is my laptop doing
# this" actually live.
CONFIG_EXTENSIONS = {".conf", ".cfg", ".ini", ".service", ".socket", ".timer",
                     ".desktop", ".rules", ".list", ".repo", ".properties",
                     ".env", ".editorconfig", ".gitconfig", ".pref"}

# Extensionless files worth reading, matched on exact name.
NAMED_FILES = {
    "dockerfile", "makefile", "cmakelists.txt", "vagrantfile", "jenkinsfile",
    "procfile", "rakefile", "gemfile", "pipfile", "justfile",
    "fstab", "hosts", "hostname", "crontab", "environment", "passwd", "group",
    "sources.list", "resolv.conf", "os-release", "lsb-release",
    ".bashrc", ".bash_profile", ".bash_aliases", ".profile", ".zshrc", ".zprofile",
    ".vimrc", ".gitconfig", ".gitignore", ".inputrc", ".xinitrc", ".xprofile",
    "readme", "license", "changelog", "todo", "notes",
}

# Directory names that never carry useful context, pruned before descending.
#
# This list is longer than it looks like it needs to be, and every entry earns
# its place. Indexing a home directory without it produced 250 000 chunks, of
# which the overwhelming majority were editor-extension bundles, minified web
# assets and browser state — one "log file" was a LevelDB store from a browsing
# session. That is slow, useless as context, and a privacy problem nobody asked
# for. The rule underneath the list: **configuration is a document, application
# state is not.**
SKIP_DIRS = {
    # version control and build output
    ".git", ".hg", ".svn", "__pycache__", "node_modules", "dist", "build",
    "target", "out", ".next", ".nuxt", ".parcel-cache", ".gradle", ".m2",
    "bower_components", "vendor", "third_party", "coverage", ".nyc_output",
    # environments and package caches
    ".venv", "venv", "env", ".env.d", "site-packages", "dist-packages",
    ".conda", "conda-meta", "miniconda3", "anaconda3", ".npm", ".yarn",
    ".cargo", ".rustup", ".pyenv", ".nvm", ".gem", ".cpan", ".bun", ".deno",
    # caches, trash and state
    ".cache", "cache", "Cache", "CachedData", "Code Cache", "GPUCache",
    ".thumbnails", ".Trash", ".trash-1000", "Trash", ".local/share/Trash",
    ".steam", ".wine", "Steam", "snap", "flatpak", ".var",
    # browser and Electron application state — never documents
    ".mozilla", ".thunderbird", "google-chrome", "chromium", "BraveSoftware",
    "Microsoft Edge", "vivaldi", "opera", "aloha", "IndexedDB",
    "Local Storage", "Session Storage", "Service Worker",
    "Local Extension Settings", "Sync Extension Settings", "Extension State",
    "blob_storage", "Crashpad", "Crash Reports", "WebStorage",
    ".vscode-server", ".vscode-insiders", ".cursor", ".antigravity-ide",
    ".continue", ".windsurf", ".idea", ".eclipse", ".docker", ".ollama",
    # tool state
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".ipynb_checkpoints",
    ".terraform", ".serverless", ".pulumi",
    # ARIA's own artifacts: models and indices are not documents
    "data", "aria_assistant.egg-info",
}

# Path *fragments*, matched against the whole path rather than one directory
# name. Every entry here used to live in SKIP_DIRS, where it was silently dead:
# the walk compares one directory name at a time, so ``.config/google-chrome``
# never equalled ``google-chrome`` and 758 chunks of Chrome profile data —
# extension manifests, a password-strength wordlist — ended up in the index and
# came back as "sources" for questions about the user's files.
SKIP_PATH_FRAGMENTS = (
    "/.local/share/Trash/",
    "/.local/share/containers/",
    "/.local/share/flatpak/",
    "/.local/state/",
    "/site-packages/",
    "/node_modules/",
)

# Names that mean "application state" inside a hidden directory and mean
# something perfectly ordinary outside one. ``~/.vscode/extensions`` is 5 000
# files of somebody else's bundled JavaScript; ``~/projects/app/extensions`` is
# the user's own code. The distinction is the hidden ancestor, so these are only
# pruned below one.
SKIP_DIRS_UNDER_HIDDEN = {
    "extensions", "CachedExtensions", "Default", "Profile 1", "Profile 2",
    "Storage", "Partitions", "databases", "Cookies", "logs", "History",
    "Sessions", "Backups", "User", "workspaceStorage", "globalStorage",
}

# Filename shapes that are generated rather than written.
_GENERATED_NAMES = re.compile(
    r"\.(min|bundle|chunk|vendor|polyfills|runtime)\.(js|css|mjs)$"
    r"|^[0-9a-f]{8,}\.(js|css|json)$"          # content-hashed asset names
    r"|-[0-9a-f]{8,}\.(js|css)$"
    r"|\.(map|lock|pyc|pyo|so|o|a|class)$"
    r"|^package-lock\.json$|^yarn\.lock$|^pnpm-lock\.yaml$|^poetry\.lock$"
    r"|^\d{6}\.log$",                           # LevelDB write-ahead logs
    re.IGNORECASE)

# Beyond this many chunks a single file stops adding retrievable meaning and
# starts crowding out everything else. The head is kept.
MAX_CHUNKS_PER_FILE = 80

# Minified or single-line generated content: no sentence structure to chunk on,
# and embedding it produces vectors that match nothing a human would ask.
_MAX_MEAN_LINE_LENGTH = 400

# Absolute prefixes that are never walked, whatever the user selects.
SKIP_PREFIXES = ("/proc", "/sys", "/dev", "/run", "/tmp", "/var/tmp",
                 "/var/cache", "/var/lib/docker", "/snap", "/swapfile", "/lost+found")

# Files above this are skipped: past a couple of megabytes of text the content is
# almost always generated, and its chunks crowd out real answers.
MAX_FILE_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class ExtractedDoc:
    path: str
    kind: str            # "prose" | "code" | "config"
    language: str
    text: str
    fingerprint: str     # content hash, for incremental maintenance


def supported_extensions(*, pdf: bool = True) -> set[str]:
    exts = set(CODE_LANGUAGES) | set(PROSE_EXTENSIONS) | set(CONFIG_EXTENSIONS)
    if pdf:
        exts |= PDF_EXTENSIONS
    return exts


def is_indexable(path: Path, *, pdf: bool = True) -> bool:
    """True if this file's format is one we can turn into useful text."""
    if is_secret_path(path, resolve=False) or _GENERATED_NAMES.search(path.name):
        return False
    suffix = path.suffix.lower()
    if suffix in supported_extensions(pdf=pdf):
        return True
    return path.name.lower() in NAMED_FILES


def _skip_dir(name: str, full: str, extra_skips: tuple[str, ...]) -> bool:
    if name in SKIP_DIRS or is_secret_path(full, resolve=False):
        return True
    if full.startswith(SKIP_PREFIXES):
        return True
    if any(fragment in full + "/" for fragment in SKIP_PATH_FRAGMENTS):
        return True
    if name in SKIP_DIRS_UNDER_HIDDEN and _has_hidden_ancestor(full):
        return True
    return any(full == s or full.startswith(s.rstrip("/") + "/") for s in extra_skips)


def _has_hidden_ancestor(full: str) -> bool:
    """True if any parent component is a dotted directory."""
    return any(part.startswith(".") and part not in (".", "..")
               for part in os.path.dirname(full).split(os.sep))


def iter_source_files(
    root: Path,
    *,
    pdf: bool = True,
    exclude: tuple[str, ...] = (),
    max_bytes: int = MAX_FILE_BYTES,
    include_hidden: bool = True,
    all_formats: bool = False,
):
    """Yield indexable files under ``root``, pruning noise directories.

    ``include_hidden`` keeps dotfiles (``.bashrc``, ``~/.config/**``) — they are
    configuration, and configuration is most of what a machine assistant is
    asked about. Hidden *caches* are excluded by name in :data:`SKIP_DIRS`
    regardless.
    """
    root = Path(root).expanduser()
    if is_secret_path(root) or root.is_symlink():
        return
    if root.is_file():
        if (all_formats or is_indexable(root, pdf=pdf)) and _size_ok(root, max_bytes):
            yield root
        return

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if not _skip_dir(d, os.path.join(dirpath, d), exclude)
            and (include_hidden or not d.startswith("."))
        )
        for name in sorted(filenames):
            if not include_hidden and name.startswith("."):
                continue
            path = Path(dirpath) / name
            if path.is_symlink():
                continue
            if is_secret_path(path, resolve=False) or (not all_formats and not is_indexable(path, pdf=pdf)):
                continue
            if not _size_ok(path, max_bytes):
                continue
            yield path


def _size_ok(path: Path, max_bytes: int) -> bool:
    try:
        return 0 < path.stat().st_size <= max_bytes
    except OSError:
        return False


def extract(path: Path) -> ExtractedDoc | None:
    """Extract one file into normalized text + metadata, or None if unreadable."""
    path = Path(path)
    if is_secret_path(path):
        return None
    ext = path.suffix.lower()
    try:
        if ext in PDF_EXTENSIONS:
            text, kind, lang = _extract_pdf(path), "prose", "pdf"
        elif ext == ".ipynb":
            text, kind, lang = _extract_notebook(path), "code", "python"
        elif ext in CODE_LANGUAGES:
            text, kind, lang = _read_text(path), "code", CODE_LANGUAGES[ext]
        elif ext in CONFIG_EXTENSIONS:
            text, kind, lang = _read_text(path), "config", ext.lstrip(".")
        elif ext in PROSE_EXTENSIONS:
            text, kind, lang = _read_text(path), "prose", ext.lstrip(".")
        elif path.name.lower() in NAMED_FILES:
            text, kind, lang = _read_text(path), "config", "text"
        else:
            return None
    except Exception:
        return None
    if not text or not text.strip():
        return None
    if _looks_binary(text) or _looks_generated(text):
        return None
    fingerprint = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]
    return ExtractedDoc(path=str(path), kind=kind, language=lang,
                        text=text, fingerprint=fingerprint)


def _looks_binary(text: str) -> bool:
    """Reject files that decoded but are not really text.

    A ``.log`` that is actually a LevelDB store decodes into replacement
    characters; embedding that wastes the budget and pollutes search results.
    """
    sample = text[:4096]
    if not sample:
        return True
    replacements = sample.count("�") + sample.count("\x00")
    return replacements > len(sample) * 0.05


def _looks_generated(text: str) -> bool:
    """Reject minified or machine-written content by its shape.

    Human-written text and code have lines. A bundle has one line of forty
    thousand characters, and every chunk cut out of it is meaningless as an
    answer to any question a person would ask.
    """
    sample = text[:200_000]
    lines = sample.count("\n") + 1
    return len(sample) / lines > _MAX_MEAN_LINE_LENGTH


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _extract_notebook(path: Path) -> str:
    """Code and markdown cells of a Jupyter notebook, without the outputs."""
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    parts: list[str] = []
    for cell in data.get("cells", []):
        source = cell.get("source") or []
        body = "".join(source) if isinstance(source, list) else str(source)
        if not body.strip():
            continue
        if cell.get("cell_type") == "markdown":
            parts.append(f"# {body}" if not body.startswith("#") else body)
        else:
            parts.append(body)
    return "\n\n".join(parts)


def _extract_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("PDF support needs 'pypdf' (conda install -c conda-forge pypdf).") from exc
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n\n".join(pages)
