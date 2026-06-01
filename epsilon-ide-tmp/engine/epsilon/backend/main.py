from __future__ import annotations

import asyncio
import builtins
import os
import sys
from pathlib import Path
from typing import Optional

import psutil
import yaml

# ── Redirect ALL print() calls to stderr ─────────────────────────────────────
_real_print = builtins.print


def _stderr_print(*args, **kwargs):
    kwargs.setdefault("file", sys.stderr)
    _real_print(*args, **kwargs)


builtins.print = _stderr_print

BACKEND_DIR = Path(__file__).resolve().parent
ENGINE_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(ENGINE_ROOT))

from backend.aether.aether_link import AetherLink
from backend.clara.potato_oracle import PotatoClaraOracle
from backend.picoclaw.potato_orchestrator import PotatoOrchestrator
from backend.tiers.bitnet_model import BitNetModel


def log(msg: str) -> None:
    _real_print(msg, file=sys.stderr, flush=True)


def print_ram(label: str) -> None:
    ram_mb = psutil.Process().memory_info().rss / (1024**2)
    log(f"  [{label}] RAM: {ram_mb:.0f} MB")


def _resolve_path(
    root: Path, value: Optional[str], default: Optional[str] = None
) -> Path:
    raw = value if value is not None else default
    if raw is None:
        raise ValueError("Missing required path in config")
    p = Path(raw).expanduser()
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def _first_gguf(chat_dir: Path) -> Optional[Path]:
    if not chat_dir.is_dir():
        return None
    ggufs = sorted(chat_dir.glob("*.gguf"))
    return ggufs[0].resolve() if ggufs else None


def _resolve_onebit_server_bin(suite: Path) -> Optional[str]:
    if sys.platform == "darwin":
        plat = "mac"
    elif sys.platform.startswith("linux"):
        plat = "linux"
    else:
        return None

    bdir = suite / "bin" / plat
    for name in ("llama-server-bitnet", "llama-server"):
        p = bdir / name
        if p.is_file() and os.access(p, os.X_OK):
            return str(p.resolve())

    for rel in (
        "bitnet/build/bin/llama-server-bitnet",
        "bitnet/build/bin/llama-server",
    ):
        p = (suite / rel).resolve()
        if p.is_file():
            return str(p)
    return None


def _server_env_for_suite(suite: Path) -> dict:
    env = os.environ.copy()
    if sys.platform == "darwin":
        lib = suite / "bin" / "mac"
        key = "DYLD_LIBRARY_PATH"
    elif sys.platform.startswith("linux"):
        lib = suite / "bin" / "linux"
        key = "LD_LIBRARY_PATH"
    else:
        return env

    if lib.is_dir():
        prev = env.get(key, "")
        env[key] = f"{lib}:{prev}" if prev else str(lib)
        log(f"[Config] {key} includes {lib}")
    return env


def load_config() -> dict:
    config_path = ENGINE_ROOT / "config.yaml"
    if not config_path.is_file():
        log(f"ERROR: config.yaml not found at {config_path}")
        sys.exit(1)
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(config_path)
    cfg["_engine_root"] = str(ENGINE_ROOT)

    suite: Optional[Path] = None
    raw_suite = (cfg.get("onebit_suite_root") or "").strip()
    if raw_suite:
        suite = Path(raw_suite).expanduser().resolve()
        if not suite.is_dir():
            log(f"ERROR: onebit_suite_root is not a directory: {suite}")
            sys.exit(1)
        cfg["_onebit_suite"] = str(suite)

    mp = cfg.get("model_path")
    mp_str = (mp or "").strip() if isinstance(mp, str) else ""

    if suite is not None:
        if not mp_str or mp_str.lower() == "auto":
            found = _first_gguf(suite / "models" / "chat")
            if not found:
                log(
                    "ERROR: No .gguf in OneBit models/chat/. "
                    "Add a model or set model_path under onebit_suite_root."
                )
                sys.exit(1)
            cfg["_model_path"] = str(found)
            log(f"[Config] Using model: {found}")
        else:
            p = Path(mp_str).expanduser()
            cfg["_model_path"] = str(
                p.resolve() if p.is_absolute() else (suite / p).resolve()
            )
    else:
        if mp_str.lower() == "auto":
            log(
                "ERROR: model_path: auto requires onebit_suite_root "
                "(or set an explicit model_path)."
            )
            sys.exit(1)
        cfg["_model_path"] = str(_resolve_path(ENGINE_ROOT, cfg.get("model_path")))

    cfg["_db_path"] = str(_resolve_path(ENGINE_ROOT, cfg.get("db_path"), "clara.db"))

    pd = cfg.get("project_dir")
    cfg["_project_dir"] = str(_resolve_path(ENGINE_ROOT, pd)) if pd else None

    threads = int(cfg.get("cpu_threads", 4) or 0)
    if threads <= 0:
        threads = max(1, (os.cpu_count() or 4))
    cfg["_cpu_threads"] = threads

    # llama-server binary: explicit, or OneBit suite layout
    sb = (cfg.get("llama_server_bin") or "").strip()
    if sb:
        cfg["_llama_server_bin"] = sb
    elif suite is not None:
        auto = _resolve_onebit_server_bin(suite)
        cfg["_llama_server_bin"] = auto
        if auto:
            log(f"[Config] OneBit server binary: {auto}")
    else:
        cfg["_llama_server_bin"] = None

    # Working directory for spawned server (BitNet expects suite root like ./onebit)
    sc = (cfg.get("server_cwd") or "").strip()
    if sc:
        cfg["_server_cwd"] = str(Path(sc).expanduser().resolve())
    elif suite is not None:
        cfg["_server_cwd"] = str(suite)
    else:
        cfg["_server_cwd"] = str(ENGINE_ROOT)

    if suite is not None:
        cfg["_server_env"] = _server_env_for_suite(suite)
    else:
        cfg["_server_env"] = None

    return cfg


def main():
    config = load_config()

    model_path = config["_model_path"]
    if not Path(model_path).is_file():
        log(f"ERROR: model file not found: {model_path}")
        sys.exit(1)

    log("=" * 45)
    log("  EPSILON ENGINE STARTING")
    log("=" * 45)
    print_ram("start")

    mode = (config.get("inference_mode") or "embedded").strip().lower()
    manage = bool(config.get("manage_server", True))

    if mode == "server" and manage and not config.get("_llama_server_bin"):
        log(
            "ERROR: No llama-server binary found. Build OneBitAI_Suite (see mac_build.sh / "
            "linux_build.sh) so bin/mac/llama-server-bitnet exists, or set llama_server_bin."
        )
        sys.exit(1)

    log(f"\n[1/4] Loading model ({mode}, manage_server={manage})...")
    model = BitNetModel(
        model_path=model_path,
        context=int(config.get("context_len", 512)),
        threads=int(config["_cpu_threads"]),
        inference_mode=mode,
        server_bin=config.get("_llama_server_bin"),
        server_cwd=config.get("_server_cwd"),
        server_port=int(config.get("server_port", 8088)),
        server_extra_args=config.get("server_extra_args") or [],
        manage_server=manage,
        server_env=config.get("_server_env"),
        server_log_disable=bool(config.get("server_log_disable", False)),
    )
    print_ram("model loaded")

    if config.get("allocate_kv_cache"):
        log("\n[2/4] Allocating KV cache (optional / experimental)...")
        from backend.inference.tinygrad_kv import SparseAttentionKVCache

        SparseAttentionKVCache(
            top_k=64,
            n_layers=32,
            n_heads=32,
            max_tokens=int(config.get("context_len", 512)),
            d_head=64,
        )
        print_ram("kv cache ready")
    else:
        log("\n[2/4] KV cache skipped (not used by HTTP/embedded path)")

    log("\n[3/4] Starting Clara...")
    clara = PotatoClaraOracle(config["_db_path"])
    proj = config.get("_project_dir")
    if config.get("crawl_on_start") and proj:
        clara.crawl(proj)
    print_ram("clara ready")

    log("\n[4/4] Starting orchestrator...")
    orchestrator = PotatoOrchestrator(model, clara)
    link = AetherLink(orchestrator)
    print_ram("orchestrator ready")

    log("\n" + "=" * 45)
    log("  ENGINE READY — waiting for requests (JSON lines on stdin)")
    log("=" * 45 + "\n")

    try:
        asyncio.run(link.run())
    except KeyboardInterrupt:
        log("\nCtrl+C received — shutting down...")
    finally:
        model.shutdown()
        log("Engine stopped.")


if __name__ == "__main__":
    main()
