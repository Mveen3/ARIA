"""Model Registry — the authority on model artifacts.

It resolves a role/tier to a concrete, verified file and enforces the
supply-chain invariant:

    No model file is loaded that has not passed integrity verification.
    Downloads occur only during setup, never in the middle of answering.

Verification is SHA-256 against the hash pinned in the manifest. A file that
fails verification is rejected and never returned to the Gateway. Downloads use
only the Python standard library (urllib) and hit Hugging Face's resolve
endpoint.
"""

from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

from runtime import paths
from runtime.console import console

from .manifest import (
    GENERATION_MODELS,
    ManifestEntry,
    entry_for_embedding,
    entry_for_reranker,
    entry_for_tier,
)

_CHUNK = 1024 * 1024  # 1 MiB streaming chunks
_MAX_ATTEMPTS = 6
_TIMEOUT = 120


class IntegrityError(RuntimeError):
    """Raised when a model file fails hash verification (: rejected, never loaded)."""


class NotProvisionedError(RuntimeError):
    """Raised when a model is requested but has not been provisioned/verified."""


class ModelRegistry:
    def __init__(self, models_dir: Path | str | None = None):
        self._dir = Path(models_dir) if models_dir else paths.models_dir()

    # ------------------------------------------------------------------ paths
    def local_path(self, entry: ManifestEntry) -> Path:
        return self._dir / entry.filename

    def is_provisioned(self, tier: str) -> bool:
        """True only if the file exists AND matches its pinned hash."""
        entry = entry_for_tier(tier)
        return self._entry_provisioned(entry)

    def is_embedding_provisioned(self, model_id: str) -> bool:
        return self._entry_provisioned(entry_for_embedding(model_id))

    def is_reranker_provisioned(self, model_id: str) -> bool:
        return self._entry_provisioned(entry_for_reranker(model_id))

    def _entry_provisioned(self, entry: ManifestEntry | None) -> bool:
        if entry is None:
            return False
        path = self.local_path(entry)
        return path.exists() and self._sha256(path) == entry.sha256

    # -------------------------------------------------------------- provision
    def provision(self, tier: str, *, progress: bool = True) -> Path:
        """Provision a generation tier (see :meth:`_provision_entry`)."""
        entry = entry_for_tier(tier)
        if entry is None:
            known = ", ".join(GENERATION_MODELS)
            raise NotProvisionedError(
                f"No manifest entry for tier '{tier}'. Known tiers: {known}.")
        return self._provision_entry(entry, progress=progress)

    def provision_embedding(self, model_id: str, *, progress: bool = True) -> Path:
        """Provision the pinned embedding model."""
        entry = entry_for_embedding(model_id)
        if entry is None:
            raise NotProvisionedError(f"No manifest entry for embedding '{model_id}'.")
        return self._provision_entry(entry, progress=progress)

    def provision_reranker(self, model_id: str, *, progress: bool = True) -> Path:
        """Provision the pinned cross-encoder reranker."""
        entry = entry_for_reranker(model_id)
        if entry is None:
            raise NotProvisionedError(f"No manifest entry for reranker '{model_id}'.")
        return self._provision_entry(entry, progress=progress)

    def _provision_entry(self, entry: ManifestEntry, *, progress: bool = True) -> Path:
        """Ensure a manifest entry's file is present and verified; download if needed.

        This is the only method that fetches anything. Returns the verified local
        path.
        """
        path = self.local_path(entry)

        # Already present and verified → nothing to do.
        if path.exists():
            if self._sha256(path) == entry.sha256:
                return path
            # Corrupt / wrong file: remove and re-fetch.
            console.detail(f"{entry.filename} failed verification; refetching.")
            path.unlink()

        self._download(entry, path, progress=progress)

        # Verify BEFORE the file is ever usable.
        actual = self._sha256(path)
        if actual != entry.sha256:
            path.unlink(missing_ok=True)
            raise IntegrityError(
                f"Integrity check FAILED for {entry.filename}:\n"
                f"  expected {entry.sha256}\n  actual   {actual}\n"
                "File rejected and deleted; it will never be loaded.")
        console.detail(f"verified {entry.filename} (sha256 OK).")
        return path

    # ---------------------------------------------------------------- resolve
    def resolve(self, tier: str) -> Path:
        """Return the verified local path for a generation tier, or refuse."""
        entry = entry_for_tier(tier)
        if entry is None:
            raise NotProvisionedError(f"No manifest entry for tier '{tier}'.")
        return self._resolve_entry(entry)

    def resolve_embedding(self, model_id: str) -> Path:
        """Return the verified local path for the pinned embedding model."""
        entry = entry_for_embedding(model_id)
        if entry is None:
            raise NotProvisionedError(f"No manifest entry for embedding '{model_id}'.")
        return self._resolve_entry(entry)

    def resolve_reranker(self, model_id: str) -> Path:
        """Return the verified local path for the pinned cross-encoder."""
        entry = entry_for_reranker(model_id)
        if entry is None:
            raise NotProvisionedError(f"No manifest entry for reranker '{model_id}'.")
        return self._resolve_entry(entry)

    def _resolve_entry(self, entry: ManifestEntry) -> Path:
        """Verified local path for a manifest entry, or refuse.

        Never downloads (that is provisioning). Re-verifies on resolve so a file
        tampered with after download is still caught before loading.
        """
        path = self.local_path(entry)
        if not path.exists():
            raise NotProvisionedError(
                f"'{entry.filename}' is not provisioned. Run provisioning first "
                f"(downloads {entry.size_bytes / 2**20:.0f} MiB).")
        if self._sha256(path) != entry.sha256:
            raise IntegrityError(
                f"{entry.filename} on disk does not match its pinned hash; refusing to load.")
        return path

    # ----------------------------------------------------------------- helpers
    def _download(self, entry: ManifestEntry, dest: Path, *, progress: bool) -> None:
        """Stream the artifact to disk, resuming a partial `.part` on retry.

        Large downloads over consumer links stall; rather than restart from zero,
        we keep the partial file and continue with an HTTP Range request, retrying
        with backoff on timeouts. The final hash check (in provision) is the real
        integrity gate, so a resumed file is still fully verified before use.
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        total = entry.size_bytes
        report = self.progress_hook if progress else None

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            have = tmp.stat().st_size if tmp.exists() else 0
            if have >= total > 0:
                break
            headers = {"User-Agent": "aria-registry"}
            if have:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(entry.url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
                    # If the server ignored our Range, restart from scratch.
                    resuming = resp.status == 206 and have > 0
                    mode = "ab" if resuming else "wb"
                    done = have if resuming else 0
                    last_pct = -1
                    with tmp.open(mode) as out:
                        while True:
                            chunk = resp.read(_CHUNK)
                            if not chunk:
                                break
                            out.write(chunk)
                            done += len(chunk)
                            if report and total:
                                pct = int(done * 100 / total)
                                if pct != last_pct:
                                    report(f"downloading {entry.filename} — {pct}% "
                                           f"({done / 2**30:.2f}/{total / 2**30:.2f} GiB)")
                                    last_pct = pct
                if tmp.stat().st_size >= total:
                    break
            except (TimeoutError, urllib.error.URLError, ConnectionError) as exc:
                if report:
                    report(f"download interrupted ({exc}); resuming "
                           f"(attempt {attempt}/{_MAX_ATTEMPTS})")
                if attempt == _MAX_ATTEMPTS:
                    raise
                time.sleep(min(2 ** attempt, 20))

        tmp.replace(dest)

    def _sha256(self, path: Path) -> str:
        """SHA-256 of a file, memoized per (path, device, inode, size, mtime, ctime) for this process.

        Verification is not cheap on a multi-gigabyte model, and it runs on every
        resolve. Caching within a single process keeps the guarantee intact — the
        key changes the moment the file does — while a session that loads the
        model, a draft and an encoder does not spend half a minute re-reading
        files it hashed seconds ago.
        """
        try:
            stat = path.stat()
        except OSError:
            return ""
        key = (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = _HASH_CACHE.get(key)
        if cached:
            return cached
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(_CHUNK), b""):
                digest.update(block)
        _HASH_CACHE[key] = digest.hexdigest()
        return _HASH_CACHE[key]

    # Progress reporting is injected so the registry never decides how output
    # looks; setup points this at its live status line.
    progress_hook = staticmethod(lambda message: console.detail(message))


_HASH_CACHE: dict[tuple[str, int, int, int, int, int], str] = {}
