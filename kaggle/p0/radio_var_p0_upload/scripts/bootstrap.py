"""Initialize or verify the three revision-pinned upstream source trees."""
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def git(*args, cwd=ROOT, check=True):
    return subprocess.run(["git", *args], cwd=cwd, check=check, text=True,
                          capture_output=True)


def bootstrap(root=ROOT):
    revisions = json.loads((root / "manifests/upstream_revisions.json").read_text())
    (root / "third_party").mkdir(exist_ok=True)
    for name, spec in revisions.items():
        relative = f"third_party/{name}"
        path = root / relative
        registered = git("ls-files", "--stage", "--", relative, cwd=root, check=False).stdout
        if registered.startswith("160000 "):
            revision = registered.split()[1]
            if revision != spec["commit"]:
                raise SystemExit(f"{name} submodule pin differs from upstream_revisions.json")
            if not (path / ".git").exists():
                git("submodule", "update", "--init", "--", relative, cwd=root)
        elif not (path / ".git").exists():
            git("clone", spec["url"], relative, cwd=root)

        if not (path / ".git").exists():
            raise SystemExit(f"Expected a Git source tree for {name}")
        if git("remote", "get-url", "origin", cwd=path).stdout.strip() != spec["url"]:
            raise SystemExit(f"Unexpected origin for {name}")
        head = git("rev-parse", "--verify", "HEAD", cwd=path, check=False).stdout.strip()
        if git("status", "--porcelain", "--untracked-files=no", cwd=path).stdout.strip():
            raise SystemExit(f"Local changes in {name}")
        if git("cat-file", "-e", f"{spec['commit']}^{{commit}}", cwd=path, check=False).returncode:
            git("fetch", "origin", spec["commit"], cwd=path)
        if head != spec["commit"]:
            git("checkout", "--detach", spec["commit"], cwd=path)
        if git("rev-parse", "HEAD", cwd=path).stdout.strip() != spec["commit"]:
            raise SystemExit(f"Could not pin {name}")
        print(f"{name} {spec['commit']}")


if __name__ == "__main__":
    try:
        bootstrap()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"{exc.cmd[1]} exited {exc.returncode}: {exc.stderr.strip()}") from exc
