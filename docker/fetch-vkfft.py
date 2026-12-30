#!/usr/bin/env python3
"""Install just the headers and license of VkFFT 1.3.4 into a build directory."""

import hashlib
import io
from pathlib import Path
import sys
import tarfile
from urllib.request import urlopen


REVISION = "066a17c17068c0f11c9298d848c2976c71fad1c1"
SHA256 = "9b6a03cce4a9aab758b4bb57357cb5e2cc15f4ab6cd00f2e35c37edf03ec2424"


def install(data, dest):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected VkFFT archive SHA-256")
    root = Path(f"VkFFT-{REVISION}")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            path = Path(member.name)
            if path == root / "LICENSE":
                relative = Path("LICENSE")
            elif path.is_relative_to(root / "vkFFT") and path.suffix == ".h":
                relative = path.relative_to(root / "vkFFT")
            else:
                continue
            if ".." in relative.parts:
                raise ValueError("Invalid archive path")
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
    if not (dest / "vkFFT.h").is_file():
        raise ValueError("Missing VkFFT headers")


if __name__ == "__main__":
    with urlopen(f"https://codeload.github.com/DTolm/VkFFT/tar.gz/{REVISION}", timeout=90) as response:
        install(response.read(), Path(sys.argv[1]))
