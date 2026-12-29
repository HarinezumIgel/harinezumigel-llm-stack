"""Conservative terminal styling shared by launcher output and startup monitoring."""

import builtins
import os
import sys
from typing import TextIO

# ANSI style codes. Users can change the standard colors through _PALETTE.
STYLE_ERROR = "31"
STYLE_ERROR_BOLD = "1;31"
STYLE_SUCCESS = "32"
STYLE_SUCCESS_BOLD = "1;32"
STYLE_WARNING = "33"
STYLE_ACCENT = "36"
STYLE_RISK = "0;91"
WARNING_ORANGE = "38;5;208"
ASSESS_RISKS = "Assess the risks"
RISK_WARNING = f"*** {ASSESS_RISKS} ***"
RISK_RECREATE_WARNING = (
    f"*** {ASSESS_RISKS} and recreate the container if appropriate. ***"
)

_COLORS = {
    "black": "30",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
    "white": "37",
    "default": "39",
}
_COLORS.update(
    {
        f"bright-{name}": str(int(code) + 60)
        for name, code in list(_COLORS.items())
        if name != "default"
    }
)
# Add the 256-color code after generating bright variants from standard codes.
_COLORS["orange"] = WARNING_ORANGE
_PALETTE = {
    "31": ("HLS_FAILURE_COLOR", "red"),
    "32": ("HLS_SUCCESS_COLOR", "green"),
    "33": ("HLS_WARNING_COLOR", "yellow"),
    "36": ("HLS_ACCENT_COLOR", "cyan"),
    "1": ("HLS_HEADING_COLOR", "default"),
}
_STATUS_COLORS = {
    "ready": "32",
    "started": "32",
    "failed": "1;31",
    "interrupted": "1;33",
    "dry-run": "36",
}


def print_banner(title: str) -> None:
    """Print the shared stack command banner."""
    message = f" {title} "
    border = "*" * (len(message) + 2)
    terminal_print(f"\n{border}\n*{message}*\n{border}\n")


def _configured_color(variable: str, default: str) -> str:
    """Return the color code that the user selected with a variable."""
    value = os.environ.get(variable, default).strip().lower()
    if value not in _COLORS:
        raise ValueError(
            f"{variable} must be one of: {', '.join(_COLORS)}; got {value!r}"
        )
    return _COLORS[value]


def terminal_style(
    text: str,
    *,
    accent: bool = False,
    code: str | None = None,
    file: TextIO | None = None,
) -> str:
    """Use standard palette colors only on the destination's interactive terminal."""
    stream = sys.stdout if file is None else file
    if (
        not stream.isatty()
        or "NO_COLOR" in os.environ
        or os.environ.get("TERM", "").lower() in ("", "dumb")
    ):
        return text
    style = code or (STYLE_ACCENT if accent else "1")
    base = style.removeprefix("1;")
    if base in _PALETTE:
        variable, default = _PALETTE[base]
        color = _configured_color(variable, default)
        if style == "1":
            style = "1" if color == "39" else f"1;{color}"
        else:
            style = f"1;{color}" if style.startswith("1;") else color
    return f"\033[{style}m{text}\033[0m"


def style_status_line(line: str) -> str:
    """Highlight launcher structure without recoloring arbitrary model logs.

    The rules are checked from top to bottom and the first match wins, so their
    order matters.
    """
    if "\033[" in line:
        return line
    text = line.strip()
    if text.startswith(
        (
            "GPU VRAM preflight",
            "Shared system memory preflight",
            "NVIDIA pre-run compatibility check",
        )
    ):
        return terminal_style(
            line, code=STYLE_SUCCESS if " passed" in text else STYLE_ERROR_BOLD
        )
    if text.startswith("Docker image:"):
        return terminal_style(line, code=STYLE_ACCENT)
    if text.startswith(("ERROR:", "Follow logs:")):
        return terminal_style(
            line,
            code=STYLE_ERROR_BOLD if text.startswith("ERROR:") else STYLE_ACCENT,
        )
    if text == "Affected models:" or text.startswith(
        ("New image creation date unavailable:", "LATEST  ")
    ):
        return terminal_style(line, code=STYLE_ACCENT)
    if text.startswith(
        ("WARNING:", "Warning:", "Startup interrupted", "Startup stopped")
    ):
        return terminal_style(line, code=STYLE_WARNING)
    if text.startswith(("READY:", "SUCCESS:", "✓", "Stopped:", "Status:   ✓")):
        return terminal_style(line, code=STYLE_SUCCESS)
    if text.startswith(("✗", "Status:   ✗")):
        return terminal_style(line, code=STYLE_ERROR_BOLD)
    if text.startswith("===") or text.endswith(":"):
        return terminal_style(line)
    if " - Unified LiteLLM" in text or " — Unified LiteLLM" in text:
        return terminal_style(line)
    if " port=" in line or text.endswith("no readiness check"):
        fields = text.split()
        if len(fields) >= 3 and (
            fields[2].startswith("port=") or fields[2:] == ["no", "readiness", "check"]
        ):
            status = fields[1]
            if status in _STATUS_COLORS:
                return terminal_style(line, code=_STATUS_COLORS[status])
    if ":" in line:
        label, rest = line.split(":", 1)
        if (
            label.startswith("  - ")
            and label.endswith(" (alias")
            and rest.startswith(" ")
        ):
            alias, separator, suffix = rest[1:].partition(")")
            if separator:
                return (
                    terminal_style(label + ":")
                    + " "
                    + terminal_style(alias + ")")
                    + suffix
                )
        if (
            label
            and (label[0].isupper() or label.startswith("vLLM "))
            and "\n" not in label
        ):
            return terminal_style(label + ":") + rest
        if label.startswith("  ") and len(label.strip().split()) <= 4:
            return terminal_style(label + ":") + rest
    if text.startswith(("Dry run", "Resolved alias", "Container already running")):
        return terminal_style(line, accent=True)
    return line


def terminal_print(
    *values: object,
    sep: str | None = " ",
    end: str | None = "\n",
    file: TextIO | None = None,
    flush: bool = False,
) -> None:
    """Style stdout and stderr errors, leaving redirected files plain."""
    separator = " " if sep is None else sep
    text = separator.join(str(value) for value in values)
    if file is None or file is sys.stdout:
        text = "\n".join(style_status_line(line) for line in text.split("\n"))
    elif file is sys.stderr and text.lstrip().startswith(("ERROR:", "FAIL ")):
        text = terminal_style(text, code=STYLE_ERROR_BOLD, file=file)
    if end == "\n" and file is None and not flush:
        builtins.print(text)
    else:
        builtins.print(text, end=end, file=file, flush=flush)
