"""Container-side mount checks, also run on each restart before becoming idle."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

MOUNTINFO = Path("/proc/self/mountinfo")


def mount_table() -> dict[str, list[list[str]]]:
    rows: dict[str, list[list[str]]] = {}
    for line in MOUNTINFO.read_text(errors="surrogateescape").splitlines():
        fields = line.split()
        target = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
        rows.setdefault(target, []).append(fields)
    return rows


def check(config: dict[str, Any], *, verify: bool) -> None:
    if Path.cwd() != Path(config["workdir"]):
        raise ValueError(f"工作目录不符，预期 {config['workdir']}")
    nfs = Path(config["nfs_root"])
    mounts = config["mounts"]
    aliases = [m for m in mounts if m["alias"]]
    base = Path.cwd().parent
    names = ("qwen3-asr-hotword/outputs", "multi-speaker-asr/outputs", "multi-speaker-asr/returns")
    pairs = {(nfs / base.name / name, base / name) for name in names}
    if {(Path(m["src"]), Path(m["dst"])) for m in aliases} != pairs:
        raise ValueError("三个 104 项目映射不符")
    targets = {m["dst"] for m in mounts}
    if str(nfs) not in targets or len(targets) != len(mounts):
        raise ValueError("缺少 104 根挂载或挂载目标重复")

    table = mount_table()
    for mount in mounts:
        dst = Path(mount["dst"])
        rows = table.get(str(dst), [])
        if len(rows) != 1 or dst.resolve(strict=True) != dst:
            raise ValueError(f"缺少唯一的独立挂载或路径含软链接 {dst}")
        fields = rows[0]
        info = dst.stat()
        if fields[2] != f"{os.major(info.st_dev)}:{os.minor(info.st_dev)}":
            raise ValueError(f"挂载设备不符 {dst}")
        if verify and (info.st_dev, info.st_ino) != (mount["dev"], mount["ino"]):
            raise ValueError(f"宿主机和容器不是同一目录 {dst}")
        mode = "rw" if mount["rw"] else "ro"
        if mode not in fields[5].split(",") or (mode == "rw" and "rw" not in fields[-1].split(",")):
            raise ValueError(f"挂载权限不符 {dst}，预期 {mode}")
        if dst == nfs or mount["alias"]:
            src = Path(mount["src"])
            suffix = src.relative_to(nfs)
            expected = config["nfs_export"].rstrip("/") + ("/" + str(suffix) if src != nfs else "")
            remote = fields[-2].rstrip("/") + fields[3].rstrip("/")
            if fields[-3] != "nfs4" or mode != "rw" or remote != expected:
                raise ValueError(f"需要可写 NFS4 {dst}，预期 {expected}，实际 {remote}")
            if (
                not dst.is_dir()
                or src.resolve(strict=True) != src
                or not dst.samefile(src)
                or info.st_dev != nfs.stat().st_dev
            ):
                raise ValueError(f"104 目录不一致 {dst} 和 {src}")
        if verify:
            print(f"{mode} {dst} ({fields[-3]})", flush=True)

    # Only probe the three project directories, after all identities are checked.
    if verify:
        for mount in aliases:
            with tempfile.TemporaryDirectory(dir=mount["dst"], prefix=".asr-probe-") as tmp:
                probe = Path(tmp) / "test"
                probe.write_bytes(b"104")
                if probe.read_bytes() != b"104":
                    raise OSError(f"104 读写回读失败 {probe}")
        print("104 三处项目目录读写通过", flush=True)


def main() -> None:
    mode = sys.argv[1]
    if mode not in {"start", "verify"}:
        raise ValueError("需要 start 或 verify")
    check(json.loads(sys.argv[2]), verify=mode == "verify")
    if mode == "start":
        os.execv("/bin/sleep", ["sleep", "infinity"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        sys.exit(f"主容器挂载核验失败，{exc}")
