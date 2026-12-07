"""Dependency-free terminal console utilities and live Code Sim TUI launcher."""
from __future__ import annotations

import os
import sys


def read_key() -> str | None:
    if os.name == "nt":
        import msvcrt

        if not msvcrt.kbhit():
            return None
        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):
            code = msvcrt.getwch()
            codes = {chr(59 + i): f"f{i + 1}" for i in range(10)}
            codes.update({
                "H": "up",
                "P": "down",
                "K": "left",
                "M": "right",
                "G": "home",
                "O": "end",
            })
            return codes.get(code)
        if key == " ":
            return "space"
        if key == "\t":
            return "tab"
        if key == "!":
            return "!"
        return {"\r": "enter", "\x1b": "escape"}.get(key, key.lower())

    import select

    if not select.select([sys.stdin], [], [], 0)[0]:
        return None
    ch = sys.stdin.read(1)
    return "space" if ch == " " else ch.lower()


def enable_ansi() -> bool:
    if os.name != "nt":
        return True
    try:
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.SetConsoleOutputCP(65001)
        handle = kernel.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        return bool(
            kernel.GetConsoleMode(handle, ctypes.byref(mode))
            and kernel.SetConsoleMode(handle, mode.value | 0x0004)
        )
    except (AttributeError, OSError):
        return False


def run_terminal(
    *,
    view: str = "simulation",
    ticks: int | None = None,
    run_id: str | None = None,
    runs_dir: str | None = None,
    guardian_dir: str | None = None,
    no_color: bool = False,
) -> int:
    """Launch the Simulation TUI or one of the live Companion Analyzers (mind, body, bodymind)."""
    once = ticks == 1
    if view == "simulation":
        from backend.guardian.supervisor import GuardianSupervisor
        from backend.simcore.terminal_sim import SimulationTerminalViewer

        sup = GuardianSupervisor(guardian_dir) if guardian_dir else None
        viewer = SimulationTerminalViewer(
            run_id=run_id,
            runs_root=runs_dir,
            guardian=sup,
            no_color=no_color,
        )
        viewer.run(max_frames=ticks)
        return 0
    if view == "mind":
        from backend.mind_cli import MindAnalyzerCLI

        return MindAnalyzerCLI(
            run_id=run_id,
            runs_root=runs_dir,
            guardian_dir=guardian_dir,
            no_color=no_color,
        ).run(once=once)
    if view == "body":
        from backend.body_cli import BodyAnalyzerCLI

        return BodyAnalyzerCLI(
            run_id=run_id,
            runs_root=runs_dir,
            guardian_dir=guardian_dir,
            no_color=no_color,
        ).run(once=once)
    if view == "bodymind":
        from backend.bodymind_cli import BodyMindAnalyzerCLI

        return BodyMindAnalyzerCLI(
            run_id=run_id,
            runs_root=runs_dir,
            guardian_dir=guardian_dir,
            no_color=no_color,
        ).run(once=once)
    raise ValueError(f"unsupported terminal view: {view!r}")
