from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from scripts import qwen_asr_main as host


@pytest.fixture
def cfg() -> dict[str, Any]:
    result: dict[str, Any] = json.loads(host.CONFIG.read_bytes())
    return result


def test_mount_plan_preserves_existing_bind_and_covers_old_returns(
    cfg: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = tmp_path / "mountinfo"
    monkeypatch.setattr(host, "MOUNTINFO", info)
    home, nfs = tmp_path / "home", tmp_path / "data_104"
    home.mkdir()
    nfs.mkdir()
    cfg.update(roots={"/host_home": str(home), "/data_104": str(nfs)}, nfs_root=str(nfs))
    models = nfs / "models"
    models.mkdir()
    cfg["protect_if_present"] = [str(models)]
    dev = nfs.stat().st_dev
    row = f"1 0 {os.major(dev)}:{os.minor(dev)} / {nfs} rw - nfs4 {cfg['nfs_export']} rw,vers=4.2"
    rows = [row]
    old = None
    for dst, src in cfg["project_aliases"].items():
        logical = home / Path(dst).relative_to("/host_home")
        logical.mkdir(parents=True)
        target = nfs / Path(src).relative_to("/data_104")
        target.mkdir(parents=True)
        cfg["project_aliases"][dst] = str(target)
        if logical.name == "outputs":
            rows.append(row.replace(f" {nfs} ", f" {logical} "))
        else:
            old = logical / "unchanged"
            old.write_text("old")
    info.write_text("\n".join(rows))
    with patch.object(Path, "samefile", return_value=True):
        plan = host.mount_plan(cfg)
    assert [m["inherited"] for m in plan if m["alias"]] == [True, True, False]
    assert old is not None and old.read_text() == "old"
    args = host.create_args(cfg, plan, "bridge", "image", "tag", "env")
    binds = [arg for arg in args if arg.startswith("type=bind")]
    assert len(binds) == 4
    assert any("returns" in arg and str(nfs) in arg for arg in binds)
    assert binds[-1].endswith(",readonly")
    assert "64g" in args and "all" in args and "--pull=never" in args
    assert all("ino" not in m for m in json.loads(args[-1])["mounts"])
    info.write_text(row.replace(" rw -", " ro -"))
    with pytest.raises(ValueError, match="104 来源"):
        host.mount_plan(cfg)


def test_expected_disk_list_and_legacy_collisions(cfg: dict[str, Any]) -> None:
    assert set(cfg["roots"]) == {
        "/host_home",
        "/home_91",
        "/data",
        "/data_91",
        "/data_103",
        "/data_104",
        "/glusterfs_103",
        "/glusterfs_104",
    }
    assert len(cfg["project_aliases"]) == 3
    history: list[dict[str, Any]] = [
        {
            "Mounts": [{"Source": "/home", "Destination": "/host_home", "Type": "bind"}],
            "Name": "legacy",
            "State": {"Status": "running"},
        }
    ]
    host.check_history(cfg, history)
    history[0]["Mounts"][0]["Destination"] = "/other"
    with pytest.raises(ValueError, match="旧挂载"):
        host.check_history(cfg, history)


def test_no_commit_for_bytecode(cfg: dict[str, Any]) -> None:
    with patch.object(
        host, "docker", return_value="C /usr/local\nA /usr/local/__pycache__/a.pyc"
    ) as d:
        assert host.image_for(cfg, {"Id": "b3c", "Image": "base"}) == "base"
        assert d.call_count == 1


def test_non_pausing_local_snapshot_only(cfg: dict[str, Any], tmp_path: Path) -> None:
    with patch.object(
        host,
        "docker",
        side_effect=[
            "A /root/miniconda3/envs/asr/lib/new.so",
            str(tmp_path),
            "100",
            "--pause",
            "snapshot",
        ],
    ) as d:
        assert host.image_for(cfg, {"Id": "b3c"}) == "snapshot"
        assert d.call_args.args == ("commit", "--pause=false", "b3c")


def test_reject_same_name_before_any_docker_mutation(cfg: dict[str, Any]) -> None:
    with (
        patch.object(host, "inventory", return_value=({"Config": {"Labels": None}}, [])),
        patch.object(host, "mount_plan", return_value=[]),
        patch.object(host, "docker") as d,
        pytest.raises(ValueError, match="同名容器"),
    ):
        host.launch(cfg, "create")
    d.assert_not_called()


def test_create_and_repeat_never_touch_old_containers(cfg: dict[str, Any]) -> None:
    source = cfg["source"] + "0" * 52
    main = "a" * 64
    gpus = "\n".join(f"GPU-{i}" for i in range(8))
    packages = json.dumps(dict.fromkeys(cfg["required_envs"], "same"))
    containers = {
        source: {
            "Id": source,
            "Name": "/b3c",
            "Image": "local",
            "State": {"Running": True, "Status": "running"},
            "HostConfig": {"NetworkMode": "default"},
            "Mounts": [],
        }
    }
    calls: list[tuple[str, ...]] = []

    def cli(*args: str, stage: str = "") -> str:
        calls.append(args)
        if args[0] == "ps":
            return "\n".join(f"{key} {rec['Name'][1:]}" for key, rec in containers.items())
        if args[:2] == ("container", "inspect"):
            return json.dumps([containers[args[-1]]])
        if args[0] == "diff":
            return ""
        if args[0] == "create":
            assert main not in containers
            assert args[args.index("--entrypoint") + 2] == "local"
            labels = dict(a.split("=", 1) for i, a in enumerate(args) if args[i - 1] == "--label")
            containers[main] = {
                "Id": main,
                "Name": "/qwen-asr-main",
                "Config": {"Labels": labels},
                "HostConfig": {"ShmSize": 64 * 2**30, "RestartPolicy": {"Name": "no"}},
                "State": {"Status": "created", "Running": False},
            }
        elif args[0] == "start":
            assert args[-1] == main
            containers[main]["State"] = {"Status": "running", "Running": True}
        elif args[0] == "update":
            assert args[-1] == main
            containers[main]["HostConfig"]["RestartPolicy"] = {"Name": "unless-stopped"}
        elif args[0] == "exec":
            assert args[1:3] == ("--workdir", cfg["workdir"])
            if host.ENV_CHECK in args:
                return packages
            assert args[3] == main
            if "nvidia-smi" in args:
                return gpus
            if "verify" in args:
                return "mounts OK"
            assert host.GPU_CHECK in args
            return '{"devices": 8}'
        else:
            raise AssertionError(args)
        return main

    with (
        patch.object(host, "docker", side_effect=cli),
        patch.object(host, "command", return_value=gpus),
        patch.object(host, "mount_plan", return_value=[]),
    ):
        for action in ("plan", "create", "create", "verify"):
            host.launch(cfg, action)
        containers[main]["HostConfig"]["RestartPolicy"] = {"Name": "no"}
        packages = packages.replace("same", "different")
        with pytest.raises(ValueError, match="首次验收"):
            host.launch(cfg, "create")
    for op in ("create", "start", "update"):
        assert sum(a[0] == op for a in calls) == 1


def test_changed_binary_without_extension(cfg: dict[str, Any]) -> None:
    assert host.changed_runtime("C /usr/bin/ffmpeg", cfg["conda"])
    assert host.changed_runtime("C /root/miniconda3/envs/aligner/bin/mfa", cfg["conda"])
