"""Private, timestamped configuration backups."""

import os
from datetime import datetime
from pathlib import Path


def write_config_backup(source: Path, content: bytes, backup_dir: Path) -> Path:
    """Create a dated backup without overwriting an existing file."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    suffix = 1
    while True:
        counter = "" if suffix == 1 else f"_{suffix}"
        path = backup_dir / f"{source.name}_{timestamp}{counter}.bak"
        try:
            fd = os.open(
                path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
            )
        except FileExistsError:
            suffix += 1
            continue
        with os.fdopen(fd, "wb") as backup:
            backup.write(content)
        return path
