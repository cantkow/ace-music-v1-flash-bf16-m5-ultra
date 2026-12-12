"""Settings: recipe.toml defaults, local.toml overrides for one Mac, then upper-case environment variables."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    model_repo: str = "ACE-Music/ACE-Music-V1-Flash"
    model_revision: str = "5d871e92f030e22ff9f2f8b1c61c78ffc7de6549"
    model_dir: str = "~/models/ACE-Music-V1-Flash"
    tensorfold_repo: str = "https://github.com/BobClawblaw/TensorFold.git"
    tensorfold_branch: str = "feat/ace-music-v1-flash"
    tensorfold_sha: str = ""
    tensorfold_src: str = ""
    zig: str = "zig"
    zig_cpu: str = "apple_m1"
    binary: str = ""
    server_binary: str = ""
    tf_cache: str = "~/.cache/ace-music-v1-flash"
    host: str = "0.0.0.0"
    port: int = 8888
    served_name: str = "ACE-Music-V1-Flash"
    api_key_file: str = ""
    duration: float = 30.0
    steps: int = 15
    sampler: str = "ab3"
    loop_depth: int = 2
    seed: int = 42
    streaming: bool = True
    draft: bool = True
    use_abc: bool = False

    @staticmethod
    def path(p: str) -> Path:
        return Path(os.path.expanduser(p))

    @property
    def model(self) -> Path:
        return self.path(self.model_dir)

    @property
    def cache(self) -> Path:
        return self.path(self.tf_cache)

    @property
    def worktree(self) -> Path:
        tag = self.tensorfold_sha[:12] if self.tensorfold_sha else self.tensorfold_branch.replace("/", "-")
        return self.cache / "engine" / tag

    @property
    def generate_bin(self) -> Path:
        """Standalone zero-Python native CLI binary (`ace-music-generate`)."""
        if self.binary:
            return self.path(self.binary)
        return self.worktree / "zig-out" / "bin" / "ace-music-generate"

    @property
    def server_bin(self) -> Path:
        """Resident HTTP server binary (`tensorfold-native`) with embedded Music Studio UI."""
        if self.server_binary:
            return self.path(self.server_binary)
        return self.worktree / "zig-out" / "native" / "bin" / "tensorfold-native"

    @property
    def pid_file(self) -> Path:
        return self.cache / "server.pid"

    @property
    def log_file(self) -> Path:
        return self.cache / "server.log"

    @property
    def resolved_served_name(self) -> str:
        return self.served_name or "ACE-Music-V1-Flash"

    def serve_command(self, host: str | None = None, port: int | None = None) -> list[str]:
        cmd = [
            str(self.server_bin),
            "serve",
            str(self.model),
            "--host",
            host or self.host,
            "--port",
            str(port or self.port),
            "--name",
            self.resolved_served_name,
            "--no-update-check",
        ]
        if self.api_key_file:
            cmd += ["--api-key-file", str(self.path(self.api_key_file))]
        return cmd


def load(root: Path = ROOT) -> Settings:
    values: dict = {}
    for name in ("recipe.toml", "local.toml"):
        f = root / name
        if f.is_file():
            for section in tomllib.loads(f.read_text()).values():
                if isinstance(section, dict):
                    values.update(section)
    s = Settings()
    for f in fields(Settings):
        if f.name in values:
            setattr(s, f.name, values[f.name])
        env = os.environ.get(f.name.upper())
        if env is not None:
            cur = getattr(s, f.name)
            if isinstance(cur, bool):
                setattr(s, f.name, env.lower() in ("1", "true", "yes", "on"))
            else:
                setattr(s, f.name, type(cur)(env))
    return s
