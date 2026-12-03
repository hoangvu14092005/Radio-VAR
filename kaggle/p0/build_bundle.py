"""Build a small Kaggle input ZIP containing only KMBC-LoRA source/config files."""
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent / "radio_var_p0_bundle.zip"


def files_to_include():
    direct = ["AGENTS.md", "README.md", "pyproject.toml"]
    for name in direct:
        path = ROOT / name
        if path.is_file():
            yield path

    for dirname in ("configs", "manifests", "src", "scripts"):
        folder = ROOT / dirname
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix.lower() in {".py", ".yaml", ".yml", ".json", ".jsonl", ".toml", ".sh"}:
                yield path

    for name in ("docs/research_decisions.md", "docs/upstream_audit.md"):
        path = ROOT / name
        if path.is_file():
            yield path


def main():
    files = list(files_to_include())
    if not files:
        raise SystemExit("No project files found")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(f"Wrote {OUTPUT} ({len(files)} files, {OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
