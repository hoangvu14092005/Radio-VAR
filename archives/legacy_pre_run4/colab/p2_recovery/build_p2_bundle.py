"""Build a lightweight ZIP bundle for running RADIO-VAR P2 Recovery on Google Colab."""
from __future__ import annotations

from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent / "radio_var_p2_recovery_bundle.zip"


def files_to_include():
    for name in ("AGENTS.md", "README.md", "pyproject.toml"):
        p = ROOT / name
        if p.is_file():
            yield p
    for dirname in ("configs", "manifests", "src", "scripts"):
        folder = ROOT / dirname
        if not folder.is_dir():
            continue
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.suffix.lower() in {".py", ".yaml", ".yml", ".json", ".jsonl", ".toml", ".sh"}:
                yield p


def main() -> None:
    files = list(files_to_include())
    if not files:
        raise SystemExit("No project files found")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            zf.write(p, p.relative_to(ROOT).as_posix())
    print(f"Wrote {OUTPUT} ({len(files)} files, {OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
