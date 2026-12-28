"""Shared provenance, atomic I/O, locking, and subprocess stage execution primitives.

Modeled directly after the reproducibility harness in `tungserver99/Malicious_quantization`.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Sequence


def require(condition: bool, message: str) -> None:
    """Raise a descriptive RuntimeError when an invariant is violated."""
    if not condition:
        raise RuntimeError(message)


def image_name(index: int) -> str:
    """Canonical zero-padded RGB filename (`sample_00000.png`)."""
    return f"sample_{int(index):05d}.png"


def sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 of a file without loading the whole file into memory."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sha256_json(value: Any) -> str:
    """Deterministic SHA-256 over canonical JSON serialization."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> Path:
    """Atomically write strict JSON (`allow_nan=False`) via a `.partial` sibling."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(dst.parent),
        prefix=f".{dst.name}.",
        suffix=".partial",
        delete=False,
    ) as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    tmp_path.replace(dst)
    return dst


def freeze(path: str | Path, value: Any) -> Path:
    """Write an immutable JSON receipt; if `path` already exists, assert exact equality."""
    dst = Path(path)
    if dst.exists():
        existing = read_json(dst)
        if existing != value:
            raise RuntimeError(f"Frozen provenance file changed: {dst}")
        return dst
    return write_json(dst, value)


def atomic_link(src: str | Path, dst: str | Path) -> None:
    """Idempotently symlink `dst -> src.resolve()`, refusing conflicting existing files."""
    src_p = Path(src).resolve()
    dst_p = Path(dst)
    if not src_p.exists():
        raise FileNotFoundError(src_p)
    if dst_p.is_symlink() and dst_p.resolve() == src_p:
        return
    if dst_p.exists() or dst_p.is_symlink():
        raise RuntimeError(f"Unexpected existing path at symlink target: {dst_p}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    dst_p.symlink_to(src_p, target_is_directory=src_p.is_dir())


def code_identity(package_dir: str | Path) -> dict[str, str]:
    """Return relative-path -> SHA-256 map of all `.py` files under `package_dir`."""
    root = Path(package_dir).resolve()
    files = sorted(root.rglob("*.py"))
    return {p.relative_to(root).as_posix(): sha256(p) for p in files if "__pycache__" not in p.parts}


def verify_image_folder(folder: str | Path, expected_rows: Sequence[dict[str, Any]], text_key: str = "text") -> str:
    """Verify `image_hashes.json` against prompt list and per-image SHA-256 digests."""
    folder_p = Path(folder)
    manifest_p = folder_p / "image_hashes.json"
    require(manifest_p.is_file(), f"Missing image_hashes.json in {folder_p}")
    manifest = read_json(manifest_p)
    require(len(manifest) == len(expected_rows), f"Image count mismatch in {folder_p}: {len(manifest)} != {len(expected_rows)}")
    for i, (entry, row) in enumerate(zip(manifest, expected_rows)):
        expected_name = entry.get("file_name", image_name(i))
        expected_text = row.get(text_key, row.get("prompt", ""))
        actual_text = entry.get("text", entry.get("prompt", ""))
        require(actual_text == expected_text, f"Prompt mismatch at {folder_p}/{i}")
        img_p = folder_p / expected_name
        require(img_p.is_file(), f"Missing image file: {img_p}")
        require(sha256(img_p) == entry["sha256"], f"Image SHA-256 changed: {img_p}")
    return sha256(manifest_p)


@contextlib.contextmanager
def exclusive_run_lock(lock_path: str | Path):
    """Acquire a non-blocking exclusive `flock` on POSIX systems (no-op fallback if unavailable)."""
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a", encoding="utf-8") as handle:
        try:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another pipeline instance holds {lp}") from exc
            try:
                yield handle
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except ImportError:
            yield handle


def run_stages_isolated(
    root: str | Path,
    module_name: str,
    stages: Iterable[str],
    extra_args: Sequence[str] = (),
    lock_name: str = ".pipeline.lock",
) -> None:
    """Execute each stage in a fresh Python subprocess, teeing stdout/stderr into `logs/<stage>.log`."""
    root_p = Path(root).resolve()
    root_p.mkdir(parents=True, exist_ok=True)
    logs_dir = root_p / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    with exclusive_run_lock(root_p / lock_name) as lock_handle:
        pass_fds = (lock_handle.fileno(),) if hasattr(os, "posix_spawn") and os.name == "posix" else ()
        for stage in stages:
            ts = datetime.now(timezone.utc).isoformat()
            print(f"[{ts}] === STAGE: {stage} ===", flush=True)
            log_file = logs_dir / f"{stage}.log"
            cmd = [sys.executable, "-m", module_name, stage, *extra_args]
            with log_file.open("a", encoding="utf-8") as lf:
                lf.write(f"\n--- [{ts}] CMD: {' '.join(cmd)} ---\n")
                lf.flush()
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    pass_fds=pass_fds,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    lf.write(line)
                    lf.flush()
                rc = proc.wait()
                if rc != 0:
                    raise SystemExit(f"Stage '{stage}' exited with code {rc}; inspect {log_file}")
