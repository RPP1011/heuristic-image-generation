"""Replace seven subject records without distributing a second curve table."""

import hashlib
import json
import sys
from pathlib import Path
from struct import pack, unpack_from

OUT = Path(__file__).resolve().parent.parent / "run/posebank"


def checked(data, manifest):
    expected = json.loads((OUT / manifest).read_bytes())["sha256"]
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Pose bank and manifest versions differ")
    return data


def records(bank):
    pos = 6 + bank[4] * 14
    for _ in range(bank[5]):
        start = pos
        pos += 1 + bank[pos]
        paths, contacts = bank[pos : pos + 2]
        pos += 2
        for _ in range(paths):
            pos += 11 + bank[pos + 2] * 4
        pos += 4 * contacts
        yield start, bank[start:pos]
    assert pos == len(bank)


def make_patch(bank):
    base = checked((OUT / "bank.bin").read_bytes(), "storage.json")
    delta = bytearray()
    for (offset, old), (_, new) in zip(records(base), records(bank), strict=True):
        if old != new:
            delta.extend(pack("<HHH", offset, len(old), len(new)))
            delta.extend(new)
    (OUT / "sections.pbs").write_bytes(delta)
    assert install() == bank


def install():
    base = checked((OUT / "bank.bin").read_bytes(), "storage.json")
    patch = (OUT / "sections.pbs").read_bytes()
    bank = bytearray()
    i = prev = 0
    while i < len(patch):
        start, old, n = unpack_from("<HHH", patch, i)
        i += 6
        bank.extend(base[prev:start])
        bank.extend(patch[i : i + n])
        prev = start + old
        i += n
    bank.extend(base[prev:])
    return checked(bytes(bank), "extended-storage.json")


if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes(install())
