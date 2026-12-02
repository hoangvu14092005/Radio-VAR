import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request

from .device import Blocked


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, digest: str) -> None:
    if not path.is_file():
        raise Blocked(f"Missing pinned checkpoint: {path}")
    if sha256(path) != digest:
        raise Blocked(f"SHA-256 mismatch: {path}")


def checkpoint_file(root: Path, item: dict, fetch: bool = False) -> None:
    path = root / item["path"]
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(item["url"], timeout=120) as source, temporary.open("wb") as out:
            shutil.copyfileobj(source, out, length=8 << 20)
        verify(temporary, item["sha256"])
        temporary.replace(path)
    verify(path, item["sha256"])


def checkpoints(root: Path, fetch: bool = False) -> None:
    manifest = json.loads((root / "manifests/checkpoints.json").read_text())
    for item in manifest["files"]:
        checkpoint_file(root, item, fetch)
    text = manifest["text_encoder"]
    path = root / text["path"]
    if fetch:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise Blocked("Install huggingface_hub to fetch the pinned T5 snapshot") from exc
        snapshot_download(text["repo"], revision=text["revision"], local_dir=path,
                          allow_patterns=text["allow_patterns"])
    if not path.is_dir():
        raise Blocked(f"Missing pinned text-encoder snapshot: {path}")
    for name, digest in text["sha256"].items():
        verify(path / name, digest)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"):
        if not (path / name).is_file():
            raise Blocked(f"Incomplete T5 snapshot: {name}")


def pinned_checkout(path: Path, revision: str) -> None:
    if not (path / ".git").exists():
        raise Blocked(f"Missing checkout: {path}. Run scripts/bootstrap.sh")
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True)
    if result.stdout.strip() != revision:
        raise Blocked(f"{path.name} must be checked out at {revision}")
    result = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                            check=True, capture_output=True, text=True)
    if result.stdout.strip():
        raise Blocked(f"{path.name} has modified upstream source")
