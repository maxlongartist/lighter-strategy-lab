"""Kill-switch: HALT file + env var watcher.

Drop a file named `HALT` in the project root OR set env LIGHTER_TCT_HALT=1
to immediately block all new entries. Remove to resume.

This is checked every loop iteration in the main loop — it's the emergency brake.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HALT_FILE = PROJECT_ROOT / "HALT"

log = logging.getLogger("lighter_tct_bot.killswitch")


def is_halted() -> bool:
    """True if HALT file exists OR env override is set."""
    if HALT_FILE.exists():
        reason = HALT_FILE.read_text(encoding="utf-8").strip() or "unknown"
        return True
    if os.environ.get("LIGHTER_TCT_HALT", "").lower() in {"1", "true", "yes"}:
        return True
    return False


def halt(reason: str) -> None:
    """Write the HALT file."""
    HALT_FILE.write_text(f"{reason}\n", encoding="utf-8")
    log.critical("KILL-SWITCH ENGAGED: %s", reason)


def resume() -> None:
    """Remove the HALT file."""
    if HALT_FILE.exists():
        HALT_FILE.unlink()
        log.info("kill-switch cleared — resuming operations")


def check_and_log() -> bool:
    """Check halt status, log if halted. Returns True if halted."""
    if is_halted():
        if HALT_FILE.exists():
            reason = HALT_FILE.read_text(encoding="utf-8").strip()
            log.warning("HALTED (file): %s", reason)
        else:
            log.warning("HALTED (env LIGHTER_TCT_HALT)")
        return True
    return False
