#!/usr/bin/env python3
"""Create or verify the single starpc work container. Never replace an existing container."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent / "configs/qwen_asr_main.workzone.json"
CHECK = HERE / "qwen_asr_main_check.py"
LABEL = "qwen-asr-main.plan"
ENV_LABEL = "qwen-asr-main.original-env"
MOUNTINFO = Path("/proc/self/mountinfo")
Record = dict[str, Any]


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def command(*args: str, stage: str = "") -> str:
    # Docker diff/commit can take minutes. Keep stdout machine-readable for the caller.
    start = time.monotonic()
    done = threading.Event()

    def progress() -> None:
        while not done.wait(15):
            print(f"{stage} · 已用 {time.monotonic() - start:.0f}s", flush=True)

    if stage:
        print(stage, flush=True)
        threading.Thread(target=progress, daemon=True).start()
    try:
        result = subprocess.run(args, stdout=subprocess.PIPE, text=True, errors="replace")
        if result.returncode:
            raise RuntimeError(f"{stage or ' '.join(args[:2])} 失败，退出码 {result.returncode}")
        return result.stdout.strip()
    finally:
        done.set()


def docker(*args: str, stage: str = "") -> str:
    return command("docker", *args, stage=stage)


def inspect_container(cid: str) -> Record:
    result: Record = json.loads(docker("container", "inspect", cid))[0]
    return result


def inventory(cfg: Record) -> tuple[Record | None, list[Record]]:
    listing = docker("ps", "-a", "--no-trunc", "--format", "{{.ID}} {{.Names}}")
    ids = dict(line.split(maxsplit=1) for line in listing.splitlines())
    main = next((inspect_container(i) for i, n in ids.items() if n == cfg["name"]), None)
    history = []
    for short in [cfg["source"], *cfg["previous"]]:
        matches = [i for i in ids if i.startswith(short)]
        require(len(matches) < 2, f"旧容器 ID 不唯一 {short}")
        if matches:
            history.append(inspect_container(matches[0]))
    return main, history


def check_history(cfg: Record, history: list[Record]) -> None:
    # Never silently import unreviewed host paths, nor silently lose an old mount.
    planned = {**cfg["roots"], **cfg["project_aliases"]}
    for old in history:
        mounts = old["Mounts"]
        print(f"{old['Name']} · {old['State']['Status']} · {len(mounts)} 项挂载")
        for item in mounts:
            dst, src = item["Destination"], item["Source"]
            if dst in cfg["project_aliases"]:
                continue  # These three now point to 104, even if historical paths differ.
            require(
                item["Type"] == "bind"
                and dst in planned
                and (src == planned[dst] or Path(src).samefile(planned[dst])),
                f"旧挂载与清单不符，保留现场 {old['Name']} {src} -> {dst}",
            )


def check_export(cfg: Record, rows: list[list[str]]) -> int:
    root = Path(cfg["nfs_root"])
    st = root.stat()
    device = f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
    exact = [r for r in rows if r[4] == str(root) and r[2] == device]
    require(len(exact) == 1, f"宿主机未挂载预期的 104 目录 {root}")
    row = exact[0]
    require(
        row[3] == "/"
        and row[-3:-1] == ["nfs4", cfg["nfs_export"]]
        and all("rw" in opts.split(",") for opts in (row[5], row[-1])),
        f"104 来源或读写权限异常 {row[3:6]} {row[-3:-1]}",
    )
    return st.st_dev


def check_marker(logical: Path, target: Path) -> None:
    marker = logical.parent / ".storage104.json"
    if not marker.exists():
        return
    data = json.loads(marker.read_bytes())
    require(data["version"] == 1, f"无法识别迁移记录 {marker}")
    item = data["mounts"].get(f"{logical.parent.name}/{logical.name}")
    if item is not None:
        st = target.stat()
        require(
            (item["dev"], item["ino"]) == (st.st_dev, st.st_ino),
            f"迁移记录与 104 目录不符 {target}",
        )


def mount_plan(cfg: Record, *, create: bool = False) -> list[Record]:
    rows = [line.split() for line in MOUNTINFO.read_text(errors="surrogateescape").splitlines()]
    device = check_export(cfg, rows)
    roots = cfg["roots"]
    targets = {r[4] for r in rows}
    home = Path(roots["/host_home"])
    plan: list[Record] = []

    def add(
        src: str, dst: str, *, rw: bool = True, alias: bool = False, inherited: bool = False
    ) -> None:
        path = Path(src)
        require(path.is_dir(), f"宿主机缺少目录 {path}，不会在本地盘代建")
        if rw:
            require(not os.statvfs(path).f_flag & os.ST_RDONLY, f"宿主机挂载只读 {src}")
        st = path.stat()
        plan.append(
            dict(
                src=src,
                dst=dst,
                rw=rw,
                alias=alias,
                inherited=inherited,
                dev=st.st_dev,
                ino=st.st_ino,
            )
        )

    for dst, src in roots.items():
        add(src, dst)
    for dst, src in cfg["project_aliases"].items():
        target = Path(src)
        logical = home / Path(dst).relative_to("/host_home")
        if (
            create
            and target.name == "returns"
            and not os.path.lexists(target)
            and target.is_relative_to(cfg["nfs_root"])
            and target.resolve() == target
            and target.parent.stat().st_dev == device
        ):
            # The legacy returns tree remains in use. Only initialize the new NFS directory.
            owner = logical.parent.stat()
            target.mkdir(mode=0o750)
            os.chown(target, owner.st_uid, owner.st_gid, follow_symlinks=False)
            print(f"新建 104 回传目录 {target}，旧回传保留")
        require(
            target.is_dir()
            and target.resolve() == target
            and target.is_relative_to(cfg["nfs_root"])
            and target.stat().st_dev == device,
            f"104 项目目录缺失或设备异常 {target}，禁止回落到根盘",
        )
        require(
            logical.is_dir() and logical.resolve() == logical,
            f"宿主机项目挂载点缺失或含软链接 {logical}",
        )
        check_marker(logical, target)
        # /home's recursive bind already carries live nested mounts. Do not stack a
        # second bind on those paths. Old, unmounted returns is covered only in Docker.
        inherited = str(logical) in targets
        require(not inherited or logical.samefile(target), f"已有挂载指向其他目录 {logical}")
        add(src, dst, alias=True, inherited=inherited)
    for path in cfg["protect_if_present"]:
        if os.path.lexists(path):
            require(Path(path).resolve(strict=True) == Path(path), f"只读保护路径含软链接 {path}")
            inherited = path in targets
            if inherited:
                require(
                    bool(os.statvfs(path).f_flag & os.ST_RDONLY),
                    f"模型目录是独立可写子挂载，不能直接继承 {path}",
                )
            add(path, path, rw=False, inherited=inherited)
    for m in plan:
        note = " (随父目录挂入)" if m["inherited"] else ""
        print(f"{'RW' if m['rw'] else 'RO'} {m['src']} -> {m['dst']}{note}")
    return plan


def changed_runtime(diff: str, conda: str) -> bool:
    """Ignore generated bytecode and package caches, not installed libraries or shell setup."""
    lines = diff.splitlines()
    parents = {str(p) for line in lines for p in Path(line[2:]).parents}
    for line in lines:
        op, path = line[:1], line[2:]
        if path.endswith((".pyc", ".pyo")) or "/__pycache__" in path:
            continue
        if path.startswith((conda + "/pkgs/", "/root/.cache/")):
            continue
        if path in ("/root/.bashrc", "/root/.profile", "/root/.condarc"):
            return True
        if path.startswith((conda + "/", "/opt/", "/usr/", "/root/.local/", "/etc/")):
            if op == "C" and path in parents:
                # Directory parents are marked changed even for a single cached file.
                continue
            return True
    return False


def image_for(cfg: Record, source: Record) -> str:
    cid = source["Id"]
    diff = docker("diff", cid, stage="检查源容器环境变更")
    if not changed_runtime(diff, cfg["conda"]):
        print("复用 b3c 本地镜像", source["Image"])
        return str(source["Image"])
    disk = docker("info", "--format", "{{.DockerRootDir}}")
    size = int(
        docker(
            "container", "inspect", "--size", "-f", "{{.SizeRw}}", cid, stage="估算源容器可写层大小"
        )
    )
    free = shutil.disk_usage(disk).free
    print(f"Docker 可用 {free / 2**30:.1f} GiB，源可写层 {size / 2**30:.1f} GiB")
    require(free > size, "Docker 可用空间小于源可写层，保留原状")
    flag = "--no-pause" if "--no-pause" in docker("commit", "--help") else "--pause=false"
    image = docker("commit", flag, cid, stage="发现环境变动，不暂停源容器，创建一次本地快照")
    print("本次本地镜像", image)
    return image


def python_bin(cfg: Record) -> str:
    return f"{cfg['conda']}/envs/{cfg['environment']}/bin/python"


def check_args(cfg: Record, mounts: list[Record], mode: str) -> list[str]:
    spec = {k: cfg[k] for k in ("workdir", "nfs_root", "nfs_export")}
    spec["mounts"] = [
        {k: v for k, v in m.items() if mode == "verify" or k not in ("dev", "ino")} for m in mounts
    ]
    return ["-IB", "-c", CHECK.read_text(), mode, json.dumps(spec, ensure_ascii=False)]


def create_args(
    cfg: Record, mounts: list[Record], network: str, image: str, tag: str, env_digest: str
) -> list[str]:
    require(not network.startswith("container:"), "源网络依赖其他容器，无法独立继承")
    args = [
        "create",
        "--name",
        cfg["name"],
        "--label",
        f"{LABEL}={tag}",
        "--label",
        f"{ENV_LABEL}={env_digest}",
        "--pull=never",
        "--init",
        "--no-healthcheck",
        "--network",
        "bridge" if network == "default" else network,
        "--workdir",
        cfg["workdir"],
        "--gpus",
        "all",
        "--env",
        "NVIDIA_VISIBLE_DEVICES=all",
        "--env",
        "CUDA_VISIBLE_DEVICES",
        "--shm-size",
        f"{cfg['shm_gib']}g",
    ]
    for m in mounts:
        if not m["inherited"]:
            spec = f"type=bind,src={m['src']},dst={m['dst']}"
            args += ["--mount", spec if m["rw"] else spec + ",readonly"]
    # Embed the read-only startup check so a restart never runs code from a mutable checkout.
    return [*args, "--entrypoint", python_bin(cfg), image, *check_args(cfg, mounts, "start")]


# Query each environment with its own interpreter. No conda activation, downloads or user caches.
ENV_CHECK = """
import hashlib, json, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
pys = sorted((root / "envs").glob("*/bin/python"))
envs = {}
for py in pys:
    if not py.is_file():
        continue
    code = ('import importlib.metadata as m, json, sys; '
            'print(json.dumps([sys.version,sorted((str(d.metadata.get("Name")),str(d.version)) '
            'for d in m.distributions())]))')
    data = subprocess.check_output([str(py), "-IB", "-c", code])
    envs[py.parents[1].name] = hashlib.sha256(data).hexdigest()
print(json.dumps(envs))
"""

GPU_CHECK = """
import json, torch
print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda,
                  "devices": torch.cuda.device_count()}))
"""
GPU_QUERY = ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]


def inside(cfg: Record, cid: str, *args: str, stage: str = "") -> str:
    return docker("exec", "--workdir", cfg["workdir"], cid, *args, stage=stage)


def envs(cfg: Record, cid: str) -> dict[str, str]:
    raw = inside(
        cfg,
        cid,
        python_bin(cfg),
        "-IB",
        "-c",
        ENV_CHECK,
        cfg["conda"],
        stage=f"核对 {cid[:12]} Conda 环境及包版本",
    )
    packages: dict[str, str] = json.loads(raw)
    require(set(cfg["required_envs"]) <= packages.keys(), f"缺少必要环境，当前有 {list(packages)}")
    return packages


def digest(packages: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(packages, sort_keys=True).encode()).hexdigest()


def compare_previous(cfg: Record, history: list[Record], expected: dict[str, str]) -> None:
    # 6cf may have changed since b3c was built. Never mix the two environments automatically.
    for old in history:
        if old["Id"].startswith(cfg["previous"][0]) and old["State"]["Running"]:
            try:
                other = envs(cfg, old["Id"])
            except (RuntimeError, ValueError, OSError) as exc:
                print(f"未能比对 6cf，保留旧环境供复核。{exc}")
                return
            different = [
                k for k in expected.keys() | other.keys() if expected.get(k) != other.get(k)
            ]
            if different:
                print("6cf 与 b3c 存在差异，沿用 b3c，请保留旧环境", sorted(different))
            else:
                print("6cf 和 b3c 的 Python 版本及包清单一致")


def verify(cfg: Record, cid: str, plan: list[Record]) -> None:
    info = inspect_container(cid)
    if not info["State"]["Running"]:
        tail = docker("logs", "--tail", "10", cid)
        raise RuntimeError(f"新容器未运行 {info['State']['Status']} {tail}")
    require(info["HostConfig"]["ShmSize"] == cfg["shm_gib"] * 2**30, "共享内存配置不符")
    print(
        inside(
            cfg,
            cid,
            python_bin(cfg),
            *check_args(cfg, plan, "verify"),
            stage="核对容器实际挂载及 104 读写",
        )
    )
    current = envs(cfg, cid)
    if info["Config"]["Labels"][ENV_LABEL] != digest(current):
        require(
            info["HostConfig"]["RestartPolicy"]["Name"] == "unless-stopped",
            "首次验收的环境与 b3c 包清单不一致，保留两个容器，请核对",
        )
        print("提示：主容器的包清单与首次创建时已有变化")
    print("Conda 环境", ", ".join(current))
    host = set(command(*GPU_QUERY).splitlines())
    gpu = set(inside(cfg, cid, *GPU_QUERY).splitlines())
    require(len(host) == cfg["gpu_count"] and host == gpu, "宿主机和主容器 GPU 数量或 UUID 不符")
    result = json.loads(
        inside(cfg, cid, python_bin(cfg), "-IB", "-c", GPU_CHECK, stage="检查 PyTorch GPU 可见性")
    )
    require(result["devices"] == len(host), f"PyTorch 未识别全部 GPU {result}")
    print(f"GPU UUID 一致 {result} · 共享内存 {cfg['shm_gib']} GiB")


def launch(cfg: Record, action: str) -> None:
    main, history = inventory(cfg)
    tag = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode() + CHECK.read_bytes()).hexdigest()
    if main is None:
        require(action != "verify", f"尚未创建 {cfg['name']}")
        check_history(cfg, history)
        require(bool(history) and history[0]["Id"].startswith(cfg["source"]), "找不到 b3c 源容器")
    else:
        labels = main["Config"].get("Labels") or {}
        require(
            labels.get(LABEL) == tag and bool(labels.get(ENV_LABEL)),
            "同名容器存在且配置不同，未替换、未重启",
        )
    plan = mount_plan(cfg, create=action == "create" and main is None)
    if action == "plan":
        print("挂载计划核对通过，未创建或修改容器")
        return

    if main is None:
        source = history[0]
        require(source["State"]["Running"], "b3c 未运行，未启动或更改它")
        packages = envs(cfg, source["Id"])
        compare_previous(cfg, history, packages)
        expected = digest(packages)
        network = source["HostConfig"]["NetworkMode"]
        image = image_for(cfg, source)
        cid = docker(*create_args(cfg, plan, network, image, tag, expected), stage="创建独立主容器")
        print(f"已创建 {cfg['name']} {cid[:12]} · 网络 {network}")
        docker("start", cid, stage="启动新容器并检查挂载")
    else:
        cid = main["Id"]
        if action == "create" and main["State"]["Status"] in {"created", "exited"}:
            docker("start", cid, stage="启动已有主容器")
        print("复用主容器", cid[:12])
    verify(cfg, cid, plan)
    policy = inspect_container(cid)["HostConfig"]["RestartPolicy"]["Name"]
    if action == "create" and policy != "unless-stopped":
        docker("update", "--restart=unless-stopped", cid)
        policy = inspect_container(cid)["HostConfig"]["RestartPolicy"]["Name"]
    require(policy == "unless-stopped", "重启策略尚未启用，请执行 create 完成验收")
    print(f"主容器验收通过 {cfg['name']} {cid[:12]} · {policy}")
    print(f"docker exec -it -w {cfg['workdir']} {cfg['name']} /bin/bash")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "create", "verify"))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_bytes())
    require(Path.cwd() == HERE.parent == Path(cfg["repo"]), f"请从宿主机 {cfg['repo']} 执行")
    require(
        os.geteuid() == 0 and socket.gethostname().split(".")[0] == cfg["host"],
        f"请在 {cfg['host']} 宿主机 root 终端执行",
    )
    # Never send local paths or operations to a remote Docker context.
    os.environ.pop("DOCKER_CONTEXT", None)
    os.environ["DOCKER_HOST"] = "unix:///var/run/docker.sock"
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    launch(cfg, args.action)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        sys.exit(f"主容器操作中止，旧容器和镜像保留。{exc}")
