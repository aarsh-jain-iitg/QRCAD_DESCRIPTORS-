"""
================================================================================
FILE: desktop.py
================================================================================
PURPOSE:
    Entry point of the CADFinder app (and of the exe): starts the local server on a
    free port and opens it in a native desktop window (pywebview / WebView2).
    Closing the window ends the program.

INPUTS:
    - none. CADFINDER_HOME env var is honoured by server.py; an optional
      "webview2" folder beside the exe is used as a fixed-version runtime.

OUTPUTS:
    - the app window; log file <home>/logs/cadfinder.log.

DEPENDENCIES:
    stdlib      : logging, multiprocessing, os, pathlib, socket, sys, threading,
                  webbrowser, winreg
    third-party : pywebview (only when a WebView2 runtime is present)
    internal    : server

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-11-27
================================================================================
"""

import multiprocessing

if __name__ == "__main__":
    # must run before anything else: frozen worker processes re-enter this file
    multiprocessing.freeze_support()

import logging
import os
import socket
import sys
import threading
import webbrowser
import winreg
from pathlib import Path

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
APP_DIR = Path(getattr(sys, "_MEIPASS", "")) if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent
EXE_DIR = Path(sys.argv[0]).resolve().parent          # folder the user sees (Nuitka standalone)
BUNDLED_RUNTIME = EXE_DIR / "webview2"                # optional fixed-version WebView2

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
# Evergreen WebView2 runtime, per Microsoft's documented detection key
WEBVIEW2_CLIENT = r"SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
WEBVIEW2_KEYS = ((winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node" + WEBVIEW2_CLIENT[len("SOFTWARE"):]),
                 (winreg.HKEY_LOCAL_MACHINE, WEBVIEW2_CLIENT),
                 (winreg.HKEY_CURRENT_USER, WEBVIEW2_CLIENT))

logger = logging.getLogger("cadfinder.desktop")


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def webview2_runtime() -> Path | str | None:
    """
    How this computer can show the app window.

    Returns
    -------
    Path
        Folder of a fixed-version WebView2 runtime shipped next to the exe.
    "evergreen"
        The system-wide WebView2 runtime is installed (Windows 11 always has it).
    None
        Neither: the caller falls back to the default web browser.
    """
    if BUNDLED_RUNTIME.is_dir() and any(BUNDLED_RUNTIME.glob("**/msedgewebview2.exe")):
        return BUNDLED_RUNTIME
    for root, path in WEBVIEW2_KEYS:
        try:
            with winreg.OpenKey(root, path) as k:
                if winreg.QueryValueEx(k, "pv")[0] not in ("", "0.0.0.0"):
                    return "evergreen"
        except OSError:
            continue
    return None


# ── CORE CLASSES / MAIN FUNCTIONS ─────────────────────────────────────────────
def main() -> None:
    # a windowed exe has no console: stdout / stderr are None
    sys.stdout = sys.stdout or open(os.devnull, "w")
    sys.stderr = sys.stderr or open(os.devnull, "w")
    import server
    log_dir = server.HOME_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, filename=log_dir / "cadfinder.log", encoding="utf-8",
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    runtime = webview2_runtime()

    if runtime is None:            # no WebView2 (older Windows 10): run in the default browser
        logger.warning("no WebView2 runtime found; opening %s in the default browser", url)
        threading.Timer(2.0, lambda: webbrowser.open(url)).start()
        server.serve(port)         # blocks: closing the browser tab leaves the server running
        return

    import webview
    webview.settings["ALLOW_DOWNLOADS"] = True       # CSV export and "Save STL"
    if isinstance(runtime, Path):
        webview.settings["WEBVIEW2_RUNTIME_PATH"] = str(runtime)
    logger.info("WebView2 runtime: %s", runtime)
    threading.Thread(target=server.serve, args=(port,), daemon=True).start()
    server.WINDOW = webview.create_window("CADFinder · Parikalp", url,
                                          width=1440, height=920, min_size=(1000, 680),
                                          background_color="#F6F4EF")
    webview.start()


if __name__ == "__main__":
    main()

# ==============================================================================
# END OF FILE: desktop.py
# ==============================================================================
# SUMMARY:
#   Starts server.py on a free local port and shows it in a desktop window.
#
# USAGE EXAMPLE:
#   $ python desktop.py
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Without any WebView2 runtime the app runs in the default browser
#         instead of its own window (drop a fixed-version runtime in
#         "webview2" beside the exe to get the window everywhere).
#
# CHANGELOG:
#   2026-11-27  Initial implementation
#   2026-11-27  WebView2 detection: bundled fixed-version runtime, else the
#               system runtime, else fall back to the default browser
# ==============================================================================
