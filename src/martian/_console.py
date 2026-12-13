"""The CLI's Rich consoles.

Rich sizes a console from the terminal, and falls back to 80 columns when no standard stream is
one: in a CI job, a pipe or a file. A table then shortens its cells and a long line wraps, so a log
shows ``pin-prompt_leakage:system_prompt:…`` for two different pins and breaks a results path in
two. :func:`make_console` gives such a console room instead.
"""

from __future__ import annotations

import os
from typing import Any

from rich.console import Console

NOT_A_TERMINAL_WIDTH = 200
"""Columns of a console whose output is not a terminal, unless ``COLUMNS`` says otherwise."""


def _no_terminal() -> bool:
    """Whether none of the standard streams is a terminal, which is when Rich assumes 80 columns."""
    for descriptor in (0, 1, 2):
        try:
            os.get_terminal_size(descriptor)
        except (AttributeError, ValueError, OSError):
            continue
        return False
    return True


def make_console(**options: Any) -> Console:
    """A Rich console with ``options``. Its width is the terminal's, or ``COLUMNS`` when that is
    set; with neither, :data:`NOT_A_TERMINAL_WIDTH` columns, not Rich's 80."""
    if "width" not in options and not os.environ.get("COLUMNS", "").isdigit() and _no_terminal():
        options["width"] = NOT_A_TERMINAL_WIDTH
    return Console(**options)
