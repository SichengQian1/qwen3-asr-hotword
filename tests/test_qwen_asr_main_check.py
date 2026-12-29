from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from scripts import qwen_asr_main_check as guard


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    nfs = tmp_path / "data_104"
    user = tmp_path / "host_home/star/q00933266"
    export = "server:/data_27T"
    mounts: list[dict[str, Any]] = []
    rows = []
    for name in (
        "",
        "qwen3-asr-hotword/outputs",
        "multi-speaker-asr/outputs",
        "multi-speaker-asr/returns",
        "models",
    ):
        alias = "/" in name
        src = nfs / user.name / name if alias else nfs / name
        dst = user / name if alias else src
        src.mkdir(parents=True, exist_ok=True)
        dst.mkdir(parents=True, exist_ok=True)
        info = dst.stat()
        mounts.append(
            dict(
                src=str(src),
                dst=str(dst),
                alias=alias,
                rw=name != "models",
                dev=info.st_dev,
                ino=info.st_ino,
            )
        )
        device = f"{os.major(info.st_dev)}:{os.minor(info.st_dev)}"
        mode = "ro" if name == "models" else "rw"
        sub = "/" + str(src.relative_to(nfs)) if name else "/"
        remote = export
        if name.endswith("returns"):
            sub, remote = "/", export + sub
        rows.append(f"1 0 {device} {sub} {dst} {mode},relatime - nfs4 {remote} rw,vers=4.2")
    info_path = tmp_path / "mountinfo"
    info_path.write_text("\n".join(rows))
    monkeypatch.setattr(guard, "MOUNTINFO", info_path)
    monkeypatch.chdir(user / "qwen3-asr-hotword")
    return dict(workdir=str(Path.cwd()), nfs_root=str(nfs), nfs_export=export, mounts=mounts)


def test_start_read_only_and_verify_probes_only_aliases(config: dict[str, Any]) -> None:
    start = json.loads(json.dumps(config))
    for mount in start["mounts"]:
        del mount["dev"], mount["ino"]
    with (
        patch.object(Path, "samefile", return_value=True),
        patch.object(os, "execv") as sleep,
        patch.object(sys, "argv", ["-c", "start", json.dumps(start)]),
        patch.object(tempfile, "TemporaryDirectory", wraps=tempfile.TemporaryDirectory) as probe,
    ):
        guard.main()
        sleep.assert_called_once_with("/bin/sleep", ["sleep", "infinity"])
        probe.assert_not_called()
        guard.check(config, verify=True)
        dirs = [c.kwargs["dir"] for c in probe.call_args_list]
        assert dirs == [m["dst"] for m in config["mounts"] if m["alias"]]
        assert all(not list(Path(d).iterdir()) for d in dirs)


@pytest.mark.parametrize(
    ("orig", "replacement"),
    [
        ("server:/data_27T", "other:/data_27T"),
        ("- nfs4", "- ext4"),
        ("rw,relatime", "ro,relatime"),
        ("rw,vers", "ro,vers"),
        ("ro,relatime", "rw,relatime"),
        ("/q00933266/qwen3-asr-hotword/outputs ", "/different "),
    ],
)
def test_wrong_mount_prevents_writes(config: dict[str, Any], orig: str, replacement: str) -> None:
    info = guard.MOUNTINFO
    info.write_text(info.read_text().replace(orig, replacement, 1))
    with (
        patch.object(Path, "samefile", return_value=True),
        patch.object(tempfile, "TemporaryDirectory") as probe,
        pytest.raises(ValueError, match="权限|NFS4"),
    ):
        guard.check(config, verify=True)
    probe.assert_not_called()


def test_alias_identity_and_host_identity(config: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="104 目录不一致"):
        guard.check(config, verify=False)
    config["mounts"][0]["ino"] += 1
    with pytest.raises(ValueError, match="宿主机"):
        guard.check(config, verify=True)


def test_stacked_alias_and_missing_mount(config: dict[str, Any]) -> None:
    rows = guard.MOUNTINFO.read_text().splitlines()
    for tail in (rows[2:], rows[1:] + [rows[1]]):
        guard.MOUNTINFO.write_text("\n".join([rows[0], *tail]))
        with pytest.raises(ValueError, match="独立挂载"):
            guard.check(config, verify=False)
