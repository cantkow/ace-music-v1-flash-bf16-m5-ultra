"""ACE-Music-V1-Flash on Apple Silicon: 100% native TensorFold Metal runtime + Music Studio UI (zero PyTorch required).

  python3 -m mac validate                  print resolved settings, pins, Studio URL, and serve command
  python3 -m mac build                     build native ace-music-generate and tensorfold-native (ReleaseFast)
  python3 -m mac up                        start resident HTTP server (0.0.0.0:8888) with Music Studio at /music
  python3 -m mac studio [--up]             open Music Studio (/music) in the default browser
  python3 -m mac down                      stop the running server
  python3 -m mac status                    pins, paths, built binaries, live server health, and Studio URL
  python3 -m mac logs [-n N]               show recent server log lines
  python3 -m mac command                   print the exact tensorfold-native serve command
  python3 -m mac launchd                   generate a macOS launchd LaunchAgent plist under tf_cache
  python3 -m mac generate "CAPTION" [...]  generate one stereo 48 kHz WAV natively via ace-music-generate
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from xml.sax.saxutils import escape

from .config import Settings, load


def run(cmd: list, **kw) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def ensure_worktree(s: Settings) -> Path:
    if s.worktree.exists():
        return s.worktree
    s.worktree.parent.mkdir(parents=True, exist_ok=True)
    if s.tensorfold_src:
        src = s.path(s.tensorfold_src)
        ref = s.tensorfold_sha or s.tensorfold_branch
        run(["git", "-C", src, "worktree", "add", "--detach", s.worktree, ref])
    else:
        run(["git", "clone", "--branch", s.tensorfold_branch, s.tensorfold_repo, s.worktree])
        if s.tensorfold_sha:
            run(["git", "-C", s.worktree, "checkout", "--detach", s.tensorfold_sha])
    return s.worktree


def build(s: Settings, _args) -> int:
    wt = ensure_worktree(s)
    zig = s.path(s.zig) if "/" in s.zig else s.zig
    run(
        [
            zig,
            "build",
            "ace-music-generate",
            "native",
            "-Doptimize=ReleaseFast",
            f"-Dcpu={s.zig_cpu}",
        ],
        cwd=wt,
    )
    print(f"generate: {s.generate_bin}")
    print(f"server:   {s.server_bin}")
    return 0


def server_url(s: Settings) -> str:
    host = "127.0.0.1" if s.host in ("0.0.0.0", "::") else s.host
    return f"http://{host}:{s.port}"


def lan_url(s: Settings) -> str | None:
    if s.host not in ("0.0.0.0", "::"):
        return None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
        finally:
            sock.close()
        if ip and not ip.startswith("127."):
            return f"http://{ip}:{s.port}"
    except Exception:
        pass
    return None


def is_healthy(s: Settings, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(f"{server_url(s)}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def read_pid(s: Settings) -> int | None:
    if not s.pid_file.is_file():
        return None
    try:
        pid = int(s.pid_file.read_text().strip())
        os.kill(pid, 0)
        return pid
    except Exception:
        return None


def _print_endpoints(s: Settings, prefix: str) -> None:
    base = server_url(s)
    print(f"{prefix}")
    print(f"  Music Studio UI: {base}/music")
    lan = lan_url(s)
    if lan:
        print(f"  LAN Studio UI:   {lan}/music")
    print(f"  Music API:       POST {base}/v1/audio/music")
    print(f"  Health / Models: {base}/health  |  {base}/v1/models")


def up(s: Settings, _args) -> int:
    if is_healthy(s):
        _print_endpoints(s, f"already running ({s.resolved_served_name})")
        return 0
    missing = [
        what
        for what, p in (
            ("the model (hf download, see README)", s.model / "config.json"),
            ("tensorfold-native (python3 -m mac build)", s.server_bin),
        )
        if not p.exists()
    ]
    if missing:
        sys.exit("missing: " + "; ".join(missing))
    s.cache.mkdir(parents=True, exist_ok=True)
    cmd = s.serve_command()
    with open(s.log_file, "ab") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    s.pid_file.write_text(f"{proc.pid}\n")
    for _ in range(180):
        if proc.poll() is not None:
            sys.exit(f"server exited with code {proc.returncode}; see {s.log_file}")
        if is_healthy(s):
            _print_endpoints(s, f"ready (pid {proc.pid}, model={s.resolved_served_name}, log={s.log_file})")
            return 0
        time.sleep(0.5)
    sys.exit(f"timed out waiting for {server_url(s)}/health; see {s.log_file}")


def studio(s: Settings, args) -> int:
    if not is_healthy(s):
        if getattr(args, "up", False):
            rc = up(s, args)
            if rc != 0:
                return rc
        else:
            sys.exit(
                f"server is not reachable at {server_url(s)}/health; run `python3 -m mac up` first "
                "(or pass `--up` to start it automatically)"
            )
    url = f"{server_url(s)}/music"
    print(f"opening {url}")
    if sys.platform == "darwin":
        subprocess.run(["open", url], check=False)
    else:
        import webbrowser

        webbrowser.open(url)
    return 0


def down(s: Settings, _args) -> int:
    pid = read_pid(s)
    if pid is None:
        print("not running (no tracked pid file)")
        s.pid_file.unlink(missing_ok=True)
        return 0
    os.kill(pid, signal.SIGTERM)
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.25)
    s.pid_file.unlink(missing_ok=True)
    print(f"stopped pid {pid}")
    return 0


def logs(s: Settings, args) -> int:
    if not s.log_file.is_file():
        print(f"no log file at {s.log_file}")
        return 0
    lines = s.log_file.read_text(errors="replace").splitlines()
    for line in lines[-args.lines :]:
        print(line)
    return 0


def command(s: Settings, _args) -> int:
    print(" ".join(shlex.quote(x) for x in s.serve_command()))
    return 0


def launchd(s: Settings, args) -> int:
    host = args.host or s.host
    port = args.port or s.port
    label = "com.tensorfold.ace-music-v1-flash"
    cmd_args = s.serve_command(host=host, port=port)
    args_xml = "\n".join(f"    <string>{escape(a)}</string>" for a in cmd_args)
    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{label}</string>
  <key>ProgramArguments</key>
  <array>
{args_xml}
  </array>
  <key>WorkingDirectory</key><string>{escape(str(s.cache))}</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>StandardOutPath</key><string>{escape(str(s.log_file))}</string>
  <key>StandardErrorPath</key><string>{escape(str(s.log_file))}</string>
</dict>
</plist>
"""
    s.cache.mkdir(parents=True, exist_ok=True)
    out = s.cache / f"{label}.plist"
    out.write_text(plist)
    print(f"wrote {out}")
    print(
        f"install: cp {out} ~/Library/LaunchAgents/ && "
        f"launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/{label}.plist"
    )
    return 0


def generate(s: Settings, args) -> int:
    missing = [
        what
        for what, p in (
            ("the model (hf download, see README)", s.model / "config.json"),
            ("ace-music-generate (python3 -m mac build)", s.generate_bin),
        )
        if not p.exists()
    ]
    if missing:
        sys.exit("missing: " + "; ".join(missing))
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str | Path] = [
        s.generate_bin,
        "--model",
        s.model,
        "--caption",
        args.caption,
        "--duration",
        str(args.duration),
        "--steps",
        str(args.steps),
        "--sampler",
        args.sampler,
        "--loop-depth",
        str(args.loop_depth),
        "--seed",
        str(args.seed),
        "-o",
        out,
    ]
    if args.lyrics:
        cmd += ["--lyrics", args.lyrics]
    if args.bpm:
        cmd += ["--bpm", str(args.bpm)]
    if args.keyscale:
        cmd += ["--keyscale", args.keyscale]
    if args.timesignature:
        cmd += ["--timesignature", args.timesignature]
    if args.abc:
        cmd.append("--abc")
    if args.whole:
        cmd.append("--whole")
    if args.no_drafter:
        cmd.append("--no-drafter")
    t0 = time.perf_counter()
    run(cmd)
    elapsed = time.perf_counter() - t0
    print(json.dumps({"wav": str(out), "duration": args.duration, "wall_s": round(elapsed, 2)}))
    return 0


def validate(s: Settings, _args) -> int:
    summary = {
        "model_repo": s.model_repo,
        "model_revision": s.model_revision,
        "model_dir": str(s.model),
        "tensorfold_repo": s.tensorfold_repo,
        "tensorfold_branch": s.tensorfold_branch,
        "tensorfold_sha": s.tensorfold_sha,
        "generate_bin": str(s.generate_bin),
        "server_bin": str(s.server_bin),
        "studio_url": f"{server_url(s)}/music",
        "serve_command": s.serve_command(),
    }
    print(json.dumps(summary, indent=2))
    return 0


def status(s: Settings, _args) -> int:
    rows = {
        "model": s.model,
        "generate": s.generate_bin,
        "server": s.server_bin,
    }
    sha_short = s.tensorfold_sha[:12] if s.tensorfold_sha else "HEAD"
    print(f"{s.model_repo} @ {s.model_revision[:8]}, engine {sha_short} ({s.tensorfold_branch})")
    for what, p in rows.items():
        print(f"{what:11} {'ok ' if p.exists() else 'MISSING'} {p}")
    live = is_healthy(s)
    print(f"{'endpoint':11} {'UP ' if live else 'DOWN'} {server_url(s)}/v1/audio/music ({s.resolved_served_name})")
    print(f"{'studio':11} {'UP ' if live else 'DOWN'} {server_url(s)}/music")
    return 0


def main() -> int:
    s = load()
    parser = argparse.ArgumentParser(
        prog="python3 -m mac",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    sub.add_parser("build")
    sub.add_parser("up")
    p_studio = sub.add_parser("studio")
    p_studio.add_argument("--up", action="store_true", help="start the server first if it is not running")
    sub.add_parser("down")
    sub.add_parser("status")
    sub.add_parser("command")
    p_logs = sub.add_parser("logs")
    p_logs.add_argument("-n", "--lines", type=int, default=40)
    p_launchd = sub.add_parser("launchd")
    p_launchd.add_argument("--host", default="")
    p_launchd.add_argument("--port", type=int, default=0)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("caption", help="musical style / instrumentation description")
    p_gen.add_argument("--lyrics", default="", help="optional lyrics with [Verse] / [Chorus] section tags")
    p_gen.add_argument("-o", "--out", default="ace-music.wav", help="output stereo 48 kHz WAV path")
    p_gen.add_argument("--duration", default=str(s.duration), help="duration in seconds or 'auto'")
    p_gen.add_argument("--bpm", default="")
    p_gen.add_argument("--keyscale", default="")
    p_gen.add_argument("--timesignature", default="")
    p_gen.add_argument("--abc", action="store_true", default=s.use_abc, help="enable ABC score planner")
    p_gen.add_argument("--steps", type=int, default=s.steps)
    p_gen.add_argument("--sampler", choices=("ab3", "euler"), default=s.sampler)
    p_gen.add_argument("--loop-depth", type=int, choices=(1, 2, 3), default=s.loop_depth)
    p_gen.add_argument("--seed", type=int, default=s.seed)
    p_gen.add_argument("--whole", action="store_true", default=not s.streaming, help="disable windowed streaming decode")
    p_gen.add_argument("--no-drafter", action="store_true", default=not s.draft, help="disable DSpark speculative drafter")

    args = parser.parse_args()
    if args.cmd == "build" and shutil.which("git") is None:
        sys.exit("git is needed")
    handlers = {
        "validate": validate,
        "build": build,
        "up": up,
        "studio": studio,
        "down": down,
        "status": status,
        "logs": logs,
        "command": command,
        "launchd": launchd,
        "generate": generate,
    }
    return handlers[args.cmd](s, args)


if __name__ == "__main__":
    raise SystemExit(main())
