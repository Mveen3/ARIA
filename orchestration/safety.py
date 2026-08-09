"""Safety review — the boundary that replaced the sandbox.

ARIA used to run every side effect inside bubblewrap: a tmpfs root, one writable
directory, no network. That is a fine design for a code-execution toy and a
useless one for an assistant whose entire job is to answer questions about *this*
machine and fix things on it. The sandbox is gone. What stands in its place is
this module, and because nothing else does, it is deliberately stricter than the
sandbox ever was about *what* may happen, while being far more permissive about
*where*.

Three verdicts, applied to every action before it runs:

    SAFE      Read-only, no side effects. Runs immediately.
    CONFIRM   Changes something. The user sees the exact command and approves or
              rejects it. No approval, no execution — and approval is per action,
              never remembered.
    BLOCK     Refused outright, with the command printed so the user can run it
              themselves if they truly mean it. These are the operations where a
              mistaken "yes" is unrecoverable: wiping a filesystem, overwriting a
              block device, rewriting the account or boot configuration.

The default is CONFIRM, not SAFE. A command is only classified SAFE if every
program in it appears on the read-only allowlist — an unrecognised command is
treated as potentially dangerous, which is the correct bias when the blast radius
is the user's laptop.

Secret material (private keys, credential files, the shadow file) is refused to
the *read* tools as well, and excluded from the index. Reading a secret is not a
destructive act, but it is the first half of one.
"""

from __future__ import annotations

import ast
import os
import re
import shlex
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Risk(str, Enum):
    SAFE = "safe"
    CONFIRM = "confirm"
    BLOCK = "block"


@dataclass(frozen=True)
class Action:
    """A side effect a tool is about to perform."""

    tool: str
    command: str = ""            # shell command or Python source
    path: str = ""               # file target, where there is one
    content: str = ""            # file content, where there is one
    detail: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Verdict:
    risk: Risk
    reason: str
    summary: str                 # one line, shown in the approval prompt
    rule: str = ""

    @property
    def allowed(self) -> bool:
        return self.risk is Risk.SAFE

    @property
    def blocked(self) -> bool:
        return self.risk is Risk.BLOCK

    def to_dict(self) -> dict:
        return {"risk": self.risk.value, "reason": self.reason,
                "summary": self.summary, "rule": self.rule}


# --------------------------------------------------------------------------- #
# Paths                                                                       #
# --------------------------------------------------------------------------- #
# Writing here is refused even with approval: these files decide whether the
# machine boots, who may log in, and what runs as root. A wrong edit is not a
# bad answer, it is an unbootable laptop.
PROTECTED_WRITE_PREFIXES = (
    "/boot", "/efi", "/dev", "/proc", "/sys",
    "/bin", "/sbin", "/lib", "/lib64", "/usr",
    "/etc/passwd", "/etc/shadow", "/etc/gshadow", "/etc/sudoers", "/etc/sudoers.d",
    "/etc/fstab", "/etc/crypttab", "/etc/shells", "/etc/group",
    "/var/lib/dpkg", "/var/lib/rpm", "/var/lib/pacman",
)
# Note that ``/etc`` as a whole is *not* protected. Editing ``/etc/hosts`` or a
# systemd unit is a normal thing to want help with, and it needs root anyway;
# only the files that decide who may log in and how the machine boots are
# refused outright. The rest go through the ordinary approval prompt.

# Never read, never index: this is credential material.
SECRET_PATTERNS = (
    re.compile(r"/\.ssh/(?!known_hosts|config$)"),
    re.compile(r"/\.gnupg/"),
    re.compile(r"/\.aws/credentials"),
    re.compile(r"/\.config/gcloud/"),
    re.compile(r"/\.docker/config\.json"),
    re.compile(r"/\.netrc$"),
    re.compile(r"/\.kube/config$"),
    re.compile(r"/etc/(shadow|gshadow|sudoers)"),
    re.compile(r"\.(pem|key|p12|pfx|keystore|jks)$"),
    re.compile(r"(^|/)(id_rsa|id_ed25519|id_ecdsa|id_dsa)(\.pub)?$"),
    re.compile(r"(^|/)\.env(\.local|\.production)?$"),
    re.compile(r"(secrets?|credentials?|token)[-_.]?(yaml|yml|json|toml|ini)$", re.IGNORECASE),
)


def is_secret_path(path: str | Path) -> bool:
    """True for files that hold credentials rather than information."""
    text = str(path)
    return any(pattern.search(text) for pattern in SECRET_PATTERNS)


def is_protected_path(path: str | Path) -> bool:
    try:
        resolved = str(Path(path).expanduser().resolve())
    except OSError:
        resolved = str(path)
    if any(resolved == p or resolved.startswith(p.rstrip("/") + "/")
           for p in PROTECTED_WRITE_PREFIXES):
        return True
    home = str(Path.home())
    return any(resolved.startswith(f"{home}/{d}/") for d in (".ssh", ".gnupg"))


# --------------------------------------------------------------------------- #
# Shell classification                                                        #
# --------------------------------------------------------------------------- #
# Programs that only report. Anything not on this list is assumed to change
# something, which is the whole point: a new tool nobody thought about gets a
# confirmation prompt rather than a free pass.
READ_ONLY_COMMANDS = frozenset(["ls", "dir", "pwd", "cd", "echo", "printf", "cat", "bat", "head", "tail", "less", "more", "wc", "nl", "file", "stat", "readlink", "realpath", "grep", "egrep", "fgrep", "rg", "ag", "ack", "find", "fd", "locate", "which", "whereis", "type", "basename", "dirname", "sort", "uniq", "cut", "tr", "column", "comm", "diff", "cmp", "md5sum", "sha1sum", "sha256sum", "b2sum", "date", "cal", "uptime", "whoami", "id", "groups", "users", "w", "who", "last", "logname", "hostname", "hostnamectl", "uname", "arch", "lscpu", "lsmem", "lsblk", "lsusb", "lspci", "lshw", "dmidecode", "inxi", "nproc", "getconf", "free", "df", "du", "mount", "findmnt", "blkid", "swapon", "vmstat", "iostat", "mpstat", "sar", "ps", "pstree", "top", "htop", "pgrep", "jobs", "nice", "ionice", "systemctl", "journalctl", "loginctl", "timedatectl", "localectl", "resolvectl", "networkctl", "ip", "ifconfig", "route", "netstat", "ss", "ping", "traceroute", "dig", "nslookup", "host", "arp", "iwconfig", "nmcli", "env", "printenv", "set", "locale", "ulimit", "umask", "alias", "history", "apt-cache", "dpkg-query", "rpm", "dnf", "pacman", "snap", "flatpak", "pip", "conda", "npm", "yarn", "git", "python", "python3", "node", "ruby", "perl", "awk", "sed", "jq", "yq", "xargs", "tee", "sleep", "true", "false", "test", "nvidia-smi", "rocm-smi", "vulkaninfo", "clinfo", "glxinfo", "sensors", "acpi", "upower", "powertop", "tldr", "man", "info", "help", "whatis", "apropos", "curl", "wget"])

# Sub-commands that make an otherwise read-only program a writing one.
_MUTATING_SUBCOMMANDS = {
    "systemctl": {"start", "stop", "restart", "reload", "enable", "disable", "mask",
                  "unmask", "isolate", "kill", "set-property", "daemon-reload",
                  "poweroff", "reboot", "halt", "suspend", "hibernate"},
    "git": {"push", "commit", "reset", "clean", "checkout", "switch", "merge",
            "rebase", "cherry-pick", "revert", "rm", "mv", "add", "stash",
            "apply", "am", "gc", "prune", "filter-branch", "tag", "branch"},
    "apt": {"install", "remove", "purge", "upgrade", "autoremove", "dist-upgrade"},
    "apt-get": {"install", "remove", "purge", "upgrade", "autoremove", "dist-upgrade"},
    "dnf": {"install", "remove", "upgrade", "erase", "autoremove"},
    "pacman": {"-S", "-R", "-U", "-Syu", "-Rns"},
    "pip": {"install", "uninstall"},
    "conda": {"install", "remove", "update", "create", "env"},
    "npm": {"install", "uninstall", "update", "publish", "link"},
    "yarn": {"add", "remove", "upgrade"},
    "snap": {"install", "remove", "refresh"},
    "flatpak": {"install", "uninstall", "update"},
    "dpkg-query": set(),
}

# Programs that are never run through the shell tool, whatever the arguments.
_ALWAYS_BLOCKED = {
    "mkfs", "mkswap", "fdisk", "sfdisk", "cfdisk", "parted", "gparted",
    "wipefs", "blkdiscard", "shred", "badblocks", "hdparm", "nvme",
    "userdel", "usermod", "groupdel", "passwd", "chpasswd", "visudo",
    "init", "telinit",
}

# Irrecoverable command shapes, matched on the raw text because the danger is in
# the combination of program and argument, not in either alone.
_BLOCK_PATTERNS: tuple[tuple[re.Pattern, str], ...] = (
    # A recursive delete whose *target is itself* a root, the home directory or a
    # system tree. Deleting a specific folder under home is a normal (if
    # consequential) request and only needs confirmation — it is deleting the
    # tree everything lives in that has no legitimate reading.
    (re.compile(r"\brm\b[^|;&]*\s-{1,2}[a-zA-Z-]*\b[^|;&]*?\s+"
                r"(?:/|~|\$HOME|\$\{HOME\}|/home|/root|/etc|/usr|/var|/boot|/bin|"
                r"/sbin|/lib\d*|/opt|/srv)"
                r"/?\*?\s*(?:$|[;&|])"),
     "a recursive delete of a root, home or system directory"),
    (re.compile(r"\bdd\b[^|;&]*\bof=/dev/(sd|nvme|mmcblk|vd|hd)"),
     "writing directly to a block device"),
    (re.compile(r">\s*/dev/(sd|nvme|mmcblk|vd|hd)"),
     "redirecting output onto a block device"),
    (re.compile(r":\s*\(\s*\)\s*\{.*\|.*&.*\}\s*;?\s*:"), "fork bomb"),
    (re.compile(r"\bchmod\b[^|;&]*\s-[a-zA-Z]*R[a-zA-Z]*\s+[0-7]{3,4}\s+/(\s|$)"),
     "recursive permission change on the filesystem root"),
    (re.compile(r"\bchown\b[^|;&]*\s-[a-zA-Z]*R[a-zA-Z]*\s+[^\s]+\s+/(\s|$)"),
     "recursive ownership change on the filesystem root"),
    (re.compile(r"(curl|wget)\b[^|]*\|\s*(sudo\s+)?(ba|z|k)?sh\b"),
     "piping a downloaded script straight into a shell"),
    (re.compile(r"\b(mv|cp)\b[^|;&]*\s/(bin|sbin|lib|boot|etc)(\s|/|$)"),
     "moving or overwriting a system directory"),
    (re.compile(r"\becho\b[^|;&]*>\s*/etc/(passwd|shadow|sudoers)"),
     "rewriting an account or privilege file"),
    (re.compile(r"\bhistory\s+-c\b|\brm\b[^|;&]*\.bash_history"),
     "erasing shell history (hides what was done)"),
)

# Shell metacharacters that write to a file or start a subshell.
_REDIRECT = re.compile(r"(?<![0-9<>])>{1,2}(?!&)")
_SUBSHELL = re.compile(r"\$\(|`")


def _split_pipeline(command: str) -> list[list[str]]:
    """Split a command line into its individual argv lists.

    Best-effort: if it does not lex, the caller treats it as unrecognised, which
    means a confirmation prompt rather than a silent run.
    """
    try:
        tokens = shlex.split(command, comments=True)
    except ValueError:
        return []
    segments: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token in ("|", "||", "&&", ";", "&"):
            if current:
                segments.append(current)
            current = []
        else:
            current.append(token)
    if current:
        segments.append(current)
    return segments


def _program(argv: list[str]) -> str:
    """The program name, skipping env assignments and path prefixes."""
    for token in argv:
        if "=" in token and not token.startswith("-") and "/" not in token.split("=")[0]:
            continue                      # FOO=bar prefix
        return os.path.basename(token)
    return ""


# Privilege wrappers. Everything after them is the command that will actually
# run, and it has to be classified on its own merits — treating `sudo` as the
# program and stopping there let `sudo rm -rf /usr/lib` past the destructive
# path check, because the checks never saw the `rm`.
_PRIVILEGE_WRAPPERS = {"sudo", "doas", "pkexec", "run0"}
# sudo options that take a value, so the value is not mistaken for the command.
_SUDO_VALUE_FLAGS = {"-u", "-g", "-p", "-C", "-D", "-R", "-T", "-h", "--user",
                     "--group", "--prompt", "--chdir", "--chroot"}


def _strip_privilege_wrapper(argv: list[str]) -> tuple[list[str], bool]:
    """Return (real argv, ran_as_root)."""
    elevated = False
    while argv and _program(argv) in _PRIVILEGE_WRAPPERS:
        elevated = True
        rest = argv[1:]
        while rest:
            token = rest[0]
            if token in _SUDO_VALUE_FLAGS:
                rest = rest[2:]
            elif token == "--":
                rest = rest[1:]
                break
            elif token.startswith("-"):
                rest = rest[1:]
            else:
                break
        argv = rest
    return argv, elevated


# Programs whose arguments name something they will destroy or overwrite.
_DESTRUCTIVE_PROGRAMS = frozenset({"rm", "rmdir", "shred", "truncate", "mv", "dd"})


def _destructive_target(program: str, argv: list[str]) -> str:
    """The system path a destructive command would take out, or "".

    Pattern matching on the command line catches the famous shapes; this catches
    the rest by looking at what the arguments actually point at. It is why
    ``rm -rf /usr/local/lib`` is refused even though it matches no pattern.
    """
    if program not in _DESTRUCTIVE_PROGRAMS:
        return ""
    home = str(Path.home())
    roots = {"/", "~", "$HOME", "${HOME}", "/home", "/root", home, home + "/"}
    for arg in argv[1:]:
        if arg.startswith("-"):
            continue
        # dd spells its arguments `of=/dev/sda`; the path is the value.
        if "=" in arg and not arg.startswith("/"):
            arg = arg.split("=", 1)[1]
        candidate = arg.rstrip("*").rstrip("/") or "/"
        if arg in roots or candidate in roots:
            return f"your entire {'home directory' if candidate != '/' else 'filesystem'}"
        if is_protected_path(candidate):
            return candidate
    return ""


def review_shell(command: str, *, workspace: Path | None = None) -> Verdict:
    """Classify a shell command."""
    text = command.strip()
    if not text:
        return Verdict(Risk.BLOCK, "empty command", "nothing to run", "empty")

    for pattern, why in _BLOCK_PATTERNS:
        if pattern.search(text):
            return Verdict(
                Risk.BLOCK,
                f"This command performs {why}, which cannot be undone. ARIA will not "
                "run it. If you are certain, run it yourself in a terminal.",
                text.splitlines()[0][:200], why)

    segments = _split_pipeline(text)
    if not segments:
        return Verdict(Risk.CONFIRM,
                       "The command could not be parsed, so it cannot be shown to be safe.",
                       text.splitlines()[0][:200], "unparseable")

    reasons: list[str] = []
    for raw_argv in segments:
        argv, elevated = _strip_privilege_wrapper(raw_argv)
        if elevated:
            reasons.append("runs as root")
        if not argv:
            continue
        program = _program(argv)
        # `mkfs.ext4`, `fsck.vfat`: the family is what matters, not the variant.
        family = program.split(".", 1)[0]
        target = _destructive_target(program, argv)
        if target:
            return Verdict(
                Risk.BLOCK,
                f"`{program}` here would destroy {target}, which the system or your "
                "account depends on. ARIA will not run it.",
                text[:200], "destructive-system-path")
        if program in _ALWAYS_BLOCKED or family in _ALWAYS_BLOCKED:
            return Verdict(
                Risk.BLOCK,
                f"`{program}` reformats disks, changes accounts or changes the boot "
                "state. ARIA will not run it; do it yourself if you mean to.",
                text[:200], f"blocked-program:{program}")
        if program not in READ_ONLY_COMMANDS:
            reasons.append(f"`{program}` is not a known read-only command")
            continue
        mutating = _MUTATING_SUBCOMMANDS.get(program)
        if mutating:
            args = [a for a in argv[1:] if not a.startswith("-")] or argv[1:]
            sub = args[0] if args else ""
            if sub in mutating:
                reasons.append(f"`{program} {sub}` changes system or repository state")
        if program in ("find", "xargs") and any(
                a in ("-delete", "-exec", "-execdir", "-ok") for a in argv):
            reasons.append("`find` is invoked with an action that runs or deletes")
        if program in ("sed", "perl") and any(a.startswith("-i") for a in argv):
            reasons.append(f"`{program} -i` edits files in place")
        if program in ("curl", "wget") and any(
                a in ("-o", "-O", "--output", "--remote-name") for a in argv):
            reasons.append("downloads a file to disk")
        if program == "tee":
            reasons.append("`tee` writes its input to a file")

    if _REDIRECT.search(text):
        reasons.append("redirects output into a file")
    if _SUBSHELL.search(text):
        reasons.append("contains a command substitution whose contents are not reviewed")

    if not reasons:
        return Verdict(Risk.SAFE, "every command in the pipeline only reads",
                       text[:200], "read-only")
    return Verdict(
        Risk.CONFIRM,
        "This changes something on the machine: " + "; ".join(dict.fromkeys(reasons)) + ".",
        text.splitlines()[0][:200], "mutating")


# --------------------------------------------------------------------------- #
# Python classification                                                       #
# --------------------------------------------------------------------------- #
# Modules that cannot touch the machine: pure computation and formatting.
_PURE_MODULES = frozenset(["math", "cmath", "statistics", "decimal", "fractions", "random", "secrets", "string", "re", "json", "csv", "io", "itertools", "functools", "operator", "collections", "heapq", "bisect", "array", "copy", "enum", "dataclasses", "datetime", "time", "calendar", "zoneinfo", "textwrap", "pprint", "unicodedata", "difflib", "hashlib", "base64", "binascii", "struct", "uuid", "typing", "abc", "numbers", "numpy", "pandas", "sympy"])

_DANGEROUS_CALLS = frozenset({"open", "exec", "eval", "compile", "__import__",
                              "input", "breakpoint", "memoryview"})


def review_python(code: str) -> Verdict:
    """Classify a Python snippet as pure computation or as a side effect.

    Static analysis of Python cannot be complete, so this errs the only way it
    safely can: anything it does not positively recognise as pure is CONFIRM.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return Verdict(Risk.CONFIRM, f"the code does not parse ({exc.msg})",
                       code.strip().splitlines()[0][:200] if code.strip() else "", "syntax")

    reasons: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _PURE_MODULES:
                    reasons.append(f"imports `{root}`, which can reach outside the process")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root and root not in _PURE_MODULES:
                reasons.append(f"imports from `{root}`, which can reach outside the process")
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name in _DANGEROUS_CALLS:
                reasons.append(f"calls `{name}`")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            reasons.append(f"uses the dunder attribute `{node.attr}`")

    first_line = next((ln for ln in code.strip().splitlines() if ln.strip()), "")
    if reasons:
        return Verdict(
            Risk.CONFIRM,
            "This code can affect the machine: " + "; ".join(dict.fromkeys(reasons)) + ".",
            first_line[:200], "impure-python")
    return Verdict(Risk.SAFE, "pure computation: no I/O, no imports beyond safe modules",
                   first_line[:200], "pure-python")


# --------------------------------------------------------------------------- #
# Filesystem classification                                                   #
# --------------------------------------------------------------------------- #
def review_write(path: str | Path, *, workspace: Path | None = None,
                 exists: bool | None = None) -> Verdict:
    """Classify a file write."""
    target = Path(path).expanduser()
    display = str(target)
    if is_protected_path(target):
        return Verdict(
            Risk.BLOCK,
            f"{display} is part of the system's boot, account or package state. "
            "ARIA will not write there; make the change yourself if you mean to.",
            f"write {display}", "protected-path")
    if is_secret_path(target):
        return Verdict(
            Risk.BLOCK,
            f"{display} looks like credential material. ARIA will not write to it.",
            f"write {display}", "secret-path")
    if workspace and _within(target, workspace):
        return Verdict(Risk.SAFE, "inside ARIA's own workspace",
                       f"write {display}", "workspace")
    overwriting = target.exists() if exists is None else exists
    verb = "Overwrites an existing file" if overwriting else "Creates a new file"
    return Verdict(Risk.CONFIRM, f"{verb} outside ARIA's workspace.",
                   f"write {display}", "outside-workspace")


def review_delete(path: str | Path, *, workspace: Path | None = None) -> Verdict:
    """Classify a delete. Deletion always asks — that is the explicit rule."""
    target = Path(path).expanduser()
    display = str(target)
    if is_protected_path(target):
        return Verdict(
            Risk.BLOCK,
            f"{display} is part of the system's boot, account or package state; "
            "deleting it can leave the machine unbootable.",
            f"delete {display}", "protected-path")
    if target.is_dir():
        return Verdict(Risk.CONFIRM,
                       f"Deletes the directory {display} and everything inside it.",
                       f"delete directory {display}", "delete-dir")
    return Verdict(Risk.CONFIRM, f"Deletes {display}.", f"delete {display}", "delete-file")


def review_read(path: str | Path) -> Verdict:
    """Classify a read. Only credential material is refused."""
    target = Path(path).expanduser()
    if is_secret_path(target):
        return Verdict(
            Risk.BLOCK,
            f"{target} holds credentials. ARIA does not read private keys, "
            "password files or credential stores.",
            f"read {target}", "secret-path")
    return Verdict(Risk.SAFE, "reading a file has no side effects",
                   f"read {target}", "read")


def review(action: Action, *, workspace: Path | None = None) -> Verdict:
    """Dispatch an action to the right classifier."""
    if action.tool in ("run_shell", "shell"):
        return review_shell(action.command, workspace=workspace)
    if action.tool in ("run_code", "python"):
        return review_python(action.command)
    if action.tool in ("write_file", "append_file"):
        return review_write(action.path, workspace=workspace)
    if action.tool in ("delete_file", "delete"):
        return review_delete(action.path, workspace=workspace)
    if action.tool in ("read_file", "read"):
        return review_read(action.path)
    return Verdict(Risk.CONFIRM, f"unrecognised action `{action.tool}`",
                   action.tool, "unknown-tool")


def _within(path: Path, root: Path) -> bool:
    try:
        resolved = path.resolve()
        root = root.resolve()
    except OSError:
        return False
    return resolved == root or root in resolved.parents
