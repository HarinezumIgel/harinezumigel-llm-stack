"""Argument parsing for the launcher command-line interface."""

from __future__ import annotations

import argparse
import sys
from typing import NoReturn

import hls_stack_support as dependencies


class _ArgumentParser(argparse.ArgumentParser):
    """Report errors in the launcher's own style."""

    def error(self, message: str) -> NoReturn:
        """Print a short error instead of the long usage text."""
        dependencies.print(f"ERROR: {self.prog}: {message}", file=sys.stderr)
        dependencies.print(f"For help, run {self.prog} --help", file=sys.stderr)
        self.exit(2)


program_name = dependencies.program_name


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the shared CLI parser for parsing and complete option help."""
    parser = _ArgumentParser(
        prog=dependencies.program_name(),
        add_help=False,
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument("models", nargs="*", metavar="MODEL")
    parser.add_argument(
        "--group", help="Select an ordered model_groups entry from config.yaml"
    )
    parser.add_argument(
        "--startup-logs",
        action="store_true",
        help="Show bounded startup logs while waiting for readiness",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress routine batch startup logs, not failure diagnostics",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        help="Readiness timeout per model in seconds (default: 900)",
    )
    parser.add_argument(
        "--start", action="store_true", help="Start the model container"
    )
    parser.add_argument("--stop", action="store_true", help="Stop the model container")
    parser.add_argument("--ps", action="store_true", help="Show container status")
    parser.add_argument(
        "--status",
        action="store_true",
        help=(
            "Show all configured models with Docker details, creation time, and "
            "LiteLLM container status (must be used alone)"
        ),
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Check configuration and environment without starting services (use alone)",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate the model container with --start (requires rebuild: true)",
    )
    parser.add_argument(
        "--no-reuse-existing",
        action="store_true",
        help="Do not reuse an existing running container during startup",
    )

    parser.add_argument(
        "--show-log",
        action="store_true",
        help="Show logs (for 'all': show vLLM + LiteLLM log paths)",
    )
    parser.add_argument(
        "--stream-log",
        action="store_true",
        help="Show and follow logs (equivalent to --show-log --follow)",
    )
    parser.add_argument(
        "--show-log-path",
        action="store_true",
        help="Show log file paths",
    )
    parser.add_argument(
        "--clean-log",
        action="store_true",
        help="Clean/truncate log files",
    )
    parser.add_argument(
        "--follow",
        "-f",
        action="store_true",
        help="Follow log output (use with --show-log or use --stream-log)",
    )
    parser.add_argument(
        "--tail", default="all", help="Log lines to show (default: all)"
    )

    parser.add_argument(
        "--dry-run", action="store_true", help="Preview actions without making changes"
    )
    parser.add_argument(
        "--list", action="store_true", help="List model aliases and groups"
    )
    parser.add_argument(
        "--help", action="store_true", help="Show examples and all CLI options"
    )
    return parser


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = build_argument_parser()
    args = parser.parse_intermixed_args()
    if args.status and len(sys.argv[1:]) != 1:
        parser.error("--status must be used alone")
    if args.check_config and len(sys.argv[1:]) != 1:
        parser.error("--check-config must be used alone")
    args.model = args.models[0] if args.models else None
    args.wait_for_startup = args.startup_timeout is not None
    if args.startup_timeout is None:
        args.startup_timeout = 900
    if args.group is not None and args.models:
        parser.error("--group cannot be combined with positional models")
    if not 0 < args.startup_timeout < float("inf"):
        parser.error("--startup-timeout must be finite and greater than zero")
    if args.quiet and args.startup_logs:
        parser.error("--quiet and --startup-logs are mutually exclusive")

    if args.stream_log and args.show_log:
        parser.error("--stream-log is mutually exclusive with --show-log")

    if args.stream_log and args.follow:
        parser.error("--stream-log is mutually exclusive with --follow")

    if args.stream_log:
        args.show_log = True
        args.follow = True

    return args
