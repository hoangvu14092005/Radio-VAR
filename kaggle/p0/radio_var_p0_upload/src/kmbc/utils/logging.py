"""Write reproducible artifacts and publish complete JSON files atomically."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path: Path, data, *, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except (TypeError, ValueError):
            stream.close()
            temporary.unlink()
            raise
    try:
        if private:
            temporary.chmod(0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
