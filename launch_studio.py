#!/usr/bin/env python3
"""
Hydraulic Master Studio Pro — One-Click Cross-Platform Launcher.

Automatically builds the C++20/CUDA engine (libitm_core) with CMake if it is
not already built, starts the Hydraulic Master Studio Pro workbench with its
built-in Python IDE & REPL console, and opens it in your default browser.

Usage:
    python3 launch_studio.py
    python3 launch_studio.py --port 8080
    python3 launch_studio.py --rebuild --cuda
    python3 launch_studio.py --no-browser
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def find_compiled_engine() -> Path | None:
    env_path = os.environ.get("ITM_CORE_LIB")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    libnames = ("libitm_core.so", "libitm_core.dylib", "itm_core.dll", "libitm_core.dll")
    for build_dir in ("build-cuda", "build"):
        for subdir in ("", "Release", "RelWithDebInfo", "Debug"):
            base = REPO_ROOT / build_dir / subdir if subdir else REPO_ROOT / build_dir
            for libname in libnames:
                candidate = base / libname
                if candidate.exists():
                    return candidate
    return None


def build_engine(use_cuda: bool = False) -> Path:
    build_dir = REPO_ROOT / ("build-cuda" if use_cuda else "build")
    print("=" * 64)
    print("  Hydraulic Master ITM — Building C++20/CUDA Engine (libitm_core)")
    print("=" * 64)

    cfg_cmd = [
        "cmake",
        "-S", str(REPO_ROOT),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if use_cuda:
        cfg_cmd.append("-DITM_ENABLE_CUDA=ON")

    print(">", " ".join(cfg_cmd))
    subprocess.run(cfg_cmd, check=True, cwd=str(REPO_ROOT))

    build_cmd = ["cmake", "--build", str(build_dir), "--config", "Release"]
    cpus = os.cpu_count() or 2
    build_cmd.extend(["-j", str(cpus)])
    print(">", " ".join(build_cmd))
    subprocess.run(build_cmd, check=True, cwd=str(REPO_ROOT))

    engine = find_compiled_engine()
    if engine is None:
        raise FileNotFoundError(
            "CMake build succeeded, but libitm_core could not be located in build/."
        )
    print(f"Engine built successfully: {engine}\n")
    return engine


def pick_available_port(host: str, preferred_port: int) -> int:
    for port in range(preferred_port, preferred_port + 25):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred_port


def _open_browser_later(url: str, delay_s: float = 0.8) -> None:
    def _worker() -> None:
        time.sleep(delay_s)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build (if needed) and launch Hydraulic Master Studio Pro."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Preferred port (default: 8080)")
    parser.add_argument("--rebuild", action="store_true", help="Force CMake rebuild before launch")
    parser.add_argument("--cuda", action="store_true", help="Enable NVIDIA CUDA build (-DITM_ENABLE_CUDA=ON)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    parser.add_argument("--inp", help="Optional EPA-SWMM 5 (.inp) sewer network to pre-load")
    args = parser.parse_args()

    engine = find_compiled_engine()
    if engine is None or args.rebuild:
        try:
            engine = build_engine(use_cuda=args.cuda)
        except FileNotFoundError as exc:
            print(f"\nERROR: {exc}", file=sys.stderr)
            print(
                "Please install CMake 3.20+ and a C++20 compiler (g++, clang++, or MSVC).",
                file=sys.stderr,
            )
            sys.exit(1)
        except subprocess.CalledProcessError as exc:
            print(f"\nERROR: Engine build failed (exit code {exc.returncode}).", file=sys.stderr)
            sys.exit(exc.returncode)
    else:
        print(f"Found compiled C++20/CUDA engine: {engine}")

    port = pick_available_port(args.host, args.port)
    if port != args.port:
        print(f"Port {args.port} is busy; using available port {port} instead.")

    url = f"http://{args.host}:{port}"
    print("-" * 64)
    print(f"  Hydraulic Master Studio Pro : {url}")
    print(f"  Built-in Python Kernel      : Python {sys.version.split()[0]} (zero extra pip deps)")
    print("  Press Ctrl+C in this window to stop the server.")
    print("-" * 64)

    if not args.no_browser:
        _open_browser_later(url)

    server_script = REPO_ROOT / "ui" / "studio_server.py"
    cmd = [sys.executable, str(server_script), "--host", args.host, "--port", str(port)]
    if args.inp:
        cmd.extend(["--inp", str(Path(args.inp).resolve())])
    try:
        subprocess.run(cmd, check=False, cwd=str(REPO_ROOT))
    except KeyboardInterrupt:
        print("\nHydraulic Master Studio Pro stopped.")


if __name__ == "__main__":
    main()
