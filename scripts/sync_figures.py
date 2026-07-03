#!/usr/bin/env python3
"""Download scJET manuscript SVG panels from the remote figure manifest.

The downloader works with SSH keys, ssh-agent, or OpenSSH interactive prompts.
It can also read manifest-named password environment variables only when
SCJET_USE_SSHPASS=1 and sshpass is installed; passwords are never written to
files or command-line arguments.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "figure_manifest.json"
LOG_DIR = ROOT / "logs"
MISSING_LOG = LOG_DIR / "missing_files.log"
ERROR_LOG = LOG_DIR / "download_errors.log"
CONTROL_PATH = "/tmp/scjet_ssh_%C"


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{timestamp()}\t{message}\n")


def clear_logs() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for path in (MISSING_LOG, ERROR_LOG):
        path.write_text("", encoding="utf-8")


def ssh_base(server: dict[str, Any], *, connect_timeout: int) -> list[str]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return [
        "ssh",
        "-p",
        str(server["port"]),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=2",
        "-o",
        "ControlMaster=auto",
        "-o",
        "ControlPersist=10m",
        "-o",
        f"ControlPath={CONTROL_PATH}",
        f"{server['user']}@{server['host']}",
    ]


def with_optional_sshpass(
    cmd: list[str],
    server: dict[str, Any],
) -> tuple[list[str], dict[str, str]]:
    """Prefix SSH/SCP commands with sshpass only when explicitly requested.

    This keeps password use opt-in and prevents credentials from appearing in
    command-line arguments. The password still lives in the child process
    environment, so SSH keys or interactive prompts remain preferable.
    """
    env = os.environ.copy()
    password_env = server.get("password_env", "")
    password = os.environ.get(password_env, "") if password_env else ""
    if os.environ.get("SCJET_USE_SSHPASS") == "1" and password:
        sshpass = shutil.which("sshpass")
        if sshpass:
            env["SSHPASS"] = password
            return [sshpass, "-e"] + cmd, env
        append_log(
            ERROR_LOG,
            f"{server['label']}\tSCJET_USE_SSHPASS=1 but sshpass is not installed; falling back to OpenSSH auth",
        )
    return cmd, env


def run_remote(
    server: dict[str, Any],
    remote_command: str,
    *,
    connect_timeout: int,
    command_timeout: int,
) -> subprocess.CompletedProcess[str]:
    cmd = ssh_base(server, connect_timeout=connect_timeout) + [remote_command]
    cmd, env = with_optional_sshpass(cmd, server)
    return subprocess.run(
        cmd,
        check=False,
        text=True,
        capture_output=True,
        timeout=command_timeout,
        env=env,
    )


def unresolved_remote_path(path: str) -> bool:
    return "..." in path or "\u2026" in path


def shell_single_quote(value: str) -> str:
    return shlex.quote(value)


def discover_remote_path(
    figure: dict[str, Any],
    server: dict[str, Any],
    *,
    connect_timeout: int,
    command_timeout: int,
) -> str | None:
    filename = figure.get("filename") or Path(figure["remote_path"]).name
    find_command = (
        "find /root -type f -name "
        f"{shell_single_quote(filename)} -print -quit 2>/dev/null"
    )
    result = run_remote(
        server,
        find_command,
        connect_timeout=connect_timeout,
        command_timeout=command_timeout,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        append_log(
            ERROR_LOG,
            f"{figure['figure_id']}\tremote discovery failed on {server['label']}: {detail}",
        )
        return None
    discovered = result.stdout.strip().splitlines()
    return discovered[0] if discovered else None


def remote_file_exists(
    figure: dict[str, Any],
    server: dict[str, Any],
    remote_path: str,
    *,
    connect_timeout: int,
    command_timeout: int,
) -> bool:
    result = run_remote(
        server,
        f"test -f {shell_single_quote(remote_path)}",
        connect_timeout=connect_timeout,
        command_timeout=command_timeout,
    )
    if result.returncode == 0:
        return True
    detail = (result.stderr or result.stdout or "").strip()
    append_log(
        MISSING_LOG,
        f"{figure['figure_id']}\tmissing remote file\t{server['label']}\t{remote_path}\t{detail}",
    )
    return False


def scp_download(
    figure: dict[str, Any],
    server: dict[str, Any],
    remote_path: str,
    local_path: Path,
    *,
    connect_timeout: int,
    command_timeout: int,
    retries: int,
) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    remote_spec = f"{server['user']}@{server['host']}:{remote_path}"
    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    cmd = [
        "scp",
        "-P",
        str(server["port"]),
        "-p",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-o",
        "ControlMaster=auto",
        "-o",
        "ControlPersist=10m",
        "-o",
        f"ControlPath={CONTROL_PATH}",
        remote_spec,
        str(tmp_path),
    ]
    cmd, env = with_optional_sshpass(cmd, server)

    for attempt in range(1, retries + 1):
        result = subprocess.run(
            cmd,
            check=False,
            text=True,
            capture_output=True,
            timeout=command_timeout,
            env=env,
        )
        if result.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
            tmp_path.replace(local_path)
            return True
        detail = (result.stderr or result.stdout or "").strip()
        append_log(
            ERROR_LOG,
            f"{figure['figure_id']}\tscp attempt {attempt}/{retries} failed\t{server['label']}\t{detail}",
        )
        if attempt < retries:
            time.sleep(min(2 * attempt, 10))

    if tmp_path.exists():
        tmp_path.unlink()
    return False


def write_resolved_manifest(manifest: dict[str, Any], output_path: Path) -> None:
    output_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--connect-timeout", type=int, default=15)
    parser.add_argument("--command-timeout", type=int, default=180)
    parser.add_argument(
        "--discover-missing",
        action="store_true",
        help="Use remote find under /root when a manifest path is unresolved or missing.",
    )
    parser.add_argument(
        "--write-resolved-manifest",
        type=Path,
        help="Write a manifest copy with discovered exact remote paths.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print intended downloads without connecting to remote servers.",
    )
    args = parser.parse_args()

    if args.retries < 1:
        parser.error("--retries must be >= 1")

    manifest = load_manifest(args.manifest)
    resolved_manifest = copy.deepcopy(manifest)
    resolved_by_id = {f["figure_id"]: f for f in resolved_manifest["figures"]}
    servers = manifest["servers"]
    clear_logs()

    downloaded: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    for figure in manifest["figures"]:
        figure_id = figure["figure_id"]
        server = servers[figure["server"]]
        remote_path = figure["remote_path"]
        local_path = ROOT / figure["local_path"]

        if args.dry_run:
            print(f"DRY-RUN {figure_id}: {server['label']}:{remote_path} -> {local_path}")
            continue

        if unresolved_remote_path(remote_path):
            if args.discover_missing:
                discovered = discover_remote_path(
                    figure,
                    server,
                    connect_timeout=args.connect_timeout,
                    command_timeout=args.command_timeout,
                )
                if discovered:
                    remote_path = discovered
                    resolved = resolved_by_id[figure_id]
                    resolved["remote_path"] = discovered
                    resolved.pop("needs_remote_path_resolution", None)
                    print(f"RESOLVED {figure_id}: {discovered}")
                else:
                    message = (
                        f"{figure_id}\tunresolved remote path\t{server['label']}\t"
                        f"{figure['remote_path']}\tfilename={figure.get('filename', '')}"
                    )
                    append_log(MISSING_LOG, message)
                    skipped.append(figure_id)
                    print(f"SKIP {figure_id}: unresolved remote path")
                    continue
            else:
                append_log(
                    MISSING_LOG,
                    f"{figure_id}\tunresolved remote path\t{server['label']}\t{remote_path}",
                )
                skipped.append(figure_id)
                print(f"SKIP {figure_id}: unresolved remote path")
                continue

        if not remote_file_exists(
            figure,
            server,
            remote_path,
            connect_timeout=args.connect_timeout,
            command_timeout=args.command_timeout,
        ):
            if args.discover_missing:
                discovered = discover_remote_path(
                    figure,
                    server,
                    connect_timeout=args.connect_timeout,
                    command_timeout=args.command_timeout,
                )
                if discovered and discovered != remote_path:
                    remote_path = discovered
                    resolved = resolved_by_id[figure_id]
                    resolved["remote_path"] = discovered
                    resolved.pop("needs_remote_path_resolution", None)
                    print(f"RESOLVED {figure_id}: {discovered}")
                else:
                    failed.append(figure_id)
                    print(f"MISSING {figure_id}: {remote_path}")
                    continue
            else:
                failed.append(figure_id)
                print(f"MISSING {figure_id}: {remote_path}")
                continue

        ok = scp_download(
            figure,
            server,
            remote_path,
            local_path,
            connect_timeout=args.connect_timeout,
            command_timeout=args.command_timeout,
            retries=args.retries,
        )
        if ok:
            downloaded.append(figure_id)
            print(f"OK {figure_id}: {local_path.relative_to(ROOT)}")
        else:
            failed.append(figure_id)
            append_log(
                MISSING_LOG,
                f"{figure_id}\tdownload failed after retries\t{server['label']}\t{remote_path}",
            )
            print(f"FAILED {figure_id}: download failed after retries")

    if args.write_resolved_manifest:
        write_resolved_manifest(resolved_manifest, args.write_resolved_manifest)
        print(f"Wrote resolved manifest: {args.write_resolved_manifest}")

    print(
        f"Summary: downloaded={len(downloaded)} skipped={len(skipped)} failed={len(failed)}"
    )
    if skipped:
        print("Skipped panels:", ", ".join(skipped))
    if failed:
        print("Failed panels:", ", ".join(failed))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
