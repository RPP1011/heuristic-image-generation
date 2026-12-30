"""Reassemble the versioned model files and verify them before installation."""

from pathlib import Path
import hashlib, json, os
import tempfile

root = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def restore():
    weights = json.loads((root / "weights.json").read_text())
    for name, info in weights.items():
        path = root / name
        if path.exists():
            if digest(path) != info["sha256"]:
                raise RuntimeError(
                    f"{name} differs from the shipped weights. Move your custom weights before restoring."
                )
            continue
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
            temp = Path(f.name)
            try:
                for k in range(info["count"]):
                    piece = root / "weights" / f"{name}.{k:03d}"
                    f.write(piece.read_bytes())
                f.flush()
                if digest(temp) != info["sha256"]:
                    raise RuntimeError(f"{name} checksum failed")
                f.close()
                os.replace(temp, path)
                print("Verified", name)
            finally:
                temp.unlink(missing_ok=True)


if __name__ == "__main__":
    restore()
