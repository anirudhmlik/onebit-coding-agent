# backend/tiers/bitnet_model.py
#
# Embedded: llama-cpp-python. Server: subprocess or external HTTP llama-server (BitNet / llama.cpp).

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional

import requests


def _resolve_server_bin(configured: Optional[str]) -> Optional[str]:
    if configured and configured.strip():
        p = Path(configured).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p.resolve())
        w = shutil.which(configured)
        if w:
            return w
        return str(p) if p.exists() else None
    for name in ("llama-server", "llama-cpp-server"):
        w = shutil.which(name)
        if w:
            return w
    for base in (Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
        for name in ("llama-server", "llama-cpp-server"):
            cand = base / name
            if cand.is_file():
                return str(cand)
    return None


class BitNetModel:
    """
    inference_mode "embedded": Llama() in-process (standard GGUF).
    inference_mode "server": HTTP to llama-server (/completion).
    manage_server False: do not spawn; connect to an existing server (e.g. ./onebit start).
    """

    def __init__(
        self,
        model_path: str,
        context: int = 512,
        threads: int = 4,
        *,
        inference_mode: str = "embedded",
        server_bin: Optional[str] = None,
        server_cwd: Optional[str] = None,
        server_port: int = 8088,
        server_extra_args: Optional[List[str]] = None,
        manage_server: bool = True,
        server_env: Optional[Dict[str, str]] = None,
        server_log_disable: bool = False,
    ):
        self._lock = Lock()
        self._process: Optional[subprocess.Popen] = None
        self._llm = None
        self._model_path = model_path
        self._context = context
        self._threads = max(1, threads)
        self._mode = (inference_mode or "embedded").strip().lower()
        self._server_cwd = server_cwd or str(Path(model_path).parent)
        self._server_port = int(server_port)
        self._server_extra = list(server_extra_args or [])
        self._manage_server = bool(manage_server)
        self._server_env = server_env
        self.server_url = f"http://127.0.0.1:{self._server_port}/completion"
        self.health_url = f"http://127.0.0.1:{self._server_port}/health"

        if self._mode == "embedded":
            self._start_embedded()
        elif self._mode == "server":
            if not self._manage_server:
                print(
                    f"[BitNetModel] Using external server at {self.health_url} "
                    f"(manage_server=false)"
                )
                self._wait_for_ready_external()
                return

            bin_path = _resolve_server_bin(server_bin)
            if not bin_path:
                raise RuntimeError(
                    "No llama-server binary found. Set llama_server_bin in config.yaml, "
                    "or onebit_suite_root for auto-detection, or use inference_mode: embedded."
                )
            self._start_server(
                bin_path, log_disable=bool(server_log_disable)
            )
        else:
            raise ValueError(
                f"Unknown inference_mode: {inference_mode!r} "
                '(use "embedded" or "server")'
            )

    def _start_embedded(self) -> None:
        from llama_cpp import Llama

        if not Path(self._model_path).is_file():
            raise FileNotFoundError(
                f"Model not found: {self._model_path}\n"
                "Place onebit.gguf next to config.yaml or set model_path / onebit_suite_root."
            )

        print(f"[BitNetModel] Loading embedded model: {self._model_path} ...")
        self._llm = Llama(
            model_path=self._model_path,
            n_ctx=self._context,
            n_threads=self._threads,
            n_gpu_layers=0,
            verbose=False,
        )
        print("[BitNetModel] Embedded model ready.")

    def _start_server(self, server_bin: str, *, log_disable: bool) -> None:
        command: List[str] = [
            server_bin,
            "-m",
            self._model_path,
            "-c",
            str(self._context),
            "-t",
            str(self._threads),
            "--port",
            str(self._server_port),
            "-ngl",
            "0",
        ]
        if log_disable:
            command.append("--log-disable")
        command.extend(self._server_extra)

        cwd = self._server_cwd or "."
        popen_env = self._server_env or os.environ.copy()

        self._process = subprocess.Popen(
            command,
            cwd=cwd,
            env=popen_env,
            stdout=subprocess.DEVNULL,
            stderr=None,
        )

        print(f"[BitNetModel] Server process started (PID {self._process.pid})")
        print(f"[BitNetModel] Loading model from {self._model_path} ...")
        self._wait_for_ready()

    def _wait_for_ready_external(self, timeout_seconds: int = 120) -> None:
        start = time.time()
        while time.time() - start <= timeout_seconds:
            try:
                r = requests.get(self.health_url, timeout=2)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    print("[BitNetModel] External server is healthy.")
                    return
            except requests.exceptions.ConnectionError:
                pass
            except Exception:
                pass
            time.sleep(1)
            print("[BitNetModel] Waiting for external server /health ...", flush=True)

        raise RuntimeError(
            f"[BitNetModel] No healthy server at {self.health_url} within "
            f"{timeout_seconds}s. Start OneBit with `./onebit start` or set "
            "manage_server: true."
        )

    def _wait_for_ready(self, timeout_seconds: int = 120) -> None:
        start = time.time()

        while True:
            if self._process is not None and self._process.poll() is not None:
                raise RuntimeError(
                    "[BitNetModel] llama-server exited during startup. "
                    "Check model path, binary, DYLD_LIBRARY_PATH, and stderr."
                )

            try:
                r = requests.get(self.health_url, timeout=2)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    elapsed = time.time() - start
                    print(
                        f"[BitNetModel] Server ready! (took {elapsed:.1f}s)"
                    )
                    return
            except requests.exceptions.ConnectionError:
                pass
            except Exception:
                pass

            if time.time() - start > timeout_seconds:
                if self._process:
                    self._process.terminate()
                raise RuntimeError(
                    f"[BitNetModel] Server did not start within {timeout_seconds}s"
                )

            time.sleep(1)
            print("[BitNetModel] Still loading model...", flush=True)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
    ) -> str:
        stops = [
            "\n\n\n",
            "```\n\n",
            "<|eot_id|>",
            "<|end_of_text|>",
        ]

        with self._lock:
            if self._llm is not None:
                try:
                    out = self._llm(
                        prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        stop=stops,
                    )
                    return (out.get("choices") or [{}])[0].get("text", "") or ""
                except Exception as e:
                    return f"# Error: {e}"

            try:
                response = requests.post(
                    self.server_url,
                    json={
                        "prompt": prompt,
                        "n_predict": max_tokens,
                        "temperature": temperature,
                        "stop": stops,
                    },
                    timeout=300,
                )
                return response.json().get("content", "")
            except requests.Timeout:
                return "# Error: model timed out"
            except requests.exceptions.ConnectionError:
                return "# Error: cannot connect to llama-server"
            except Exception as e:
                return f"# Error: {e}"

    def is_alive(self) -> bool:
        if self._llm is not None:
            return True
        if not self._manage_server:
            return True
        if self._process is None:
            return False
        return self._process.poll() is None

    def shutdown(self) -> None:
        if self._llm is not None:
            print("[BitNetModel] Releasing embedded model...")
            self._llm = None
            return
        if not self._manage_server:
            print("[BitNetModel] External server left running.")
            return
        if self._process and self._process.poll() is None:
            print("[BitNetModel] Shutting down server...")
            self._process.terminate()
            self._process.wait()
            print("[BitNetModel] Server stopped.")
