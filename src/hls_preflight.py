"""GPU and NVIDIA driver startup preflight checks."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, cast
from urllib.error import URLError
from urllib.parse import quote, urlparse
from urllib.request import urlopen

from hls_terminal import terminal_print as print

_IMAGE_DOWNLOAD_LICENSE_NOTICE = (
    "Before downloading, review and accept the image publisher's license terms "
    "and any required access agreement."
)


class CommandRunner(Protocol):
    """Callable interface used to run checked host and Docker commands."""

    def __call__(
        self,
        command: list[str],
        *,
        capture: bool = True,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]: ...


def extract_nvidia_driver_mismatch(message: str) -> tuple[str, str] | None:
    """Extract required/detected driver versions from NVIDIA runtime errors."""
    match = re.search(
        r"NVIDIA Driver Release\s+([0-9]+(?:\.[0-9]+){1,2})\s+or later,\s+"
        r"but version\s+([0-9]+(?:\.[0-9]+){1,2})\s+was detected",
        message,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    return match.group(1), match.group(2)


class PreflightChecks:
    """Run GPU capacity and Docker/NVIDIA compatibility checks before startup."""

    def __init__(self, image: str, command_runner: CommandRunner) -> None:
        self.image = image
        self._run_command = command_runner
        self.newer_tag_filters: list[str] = []

    def check_image_available(self, *, include_id: bool = False) -> str | None:
        """Require the configured image to exist locally before launching."""
        command = ["docker", "image", "inspect"]
        if include_id:
            command.append("--format={{.Id}}")
        command.append(self.image)
        try:
            result = self._run_command(command, capture=True)
        except OSError as exc:
            raise RuntimeError(
                f"Could not inspect Docker image {self.image!r}: {exc}"
            ) from exc
        if result.returncode == 0:
            if not include_id:
                return None
            image_id = result.stdout.strip()
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
                raise RuntimeError(
                    f"Could not determine local image ID for {self.image!r}: "
                    "Docker returned an invalid image ID."
                )
            return image_id
        detail = result.stderr.strip()
        if "no such image" in detail.lower() or "no such object" in detail.lower():
            command = shlex.join(["docker", "pull", self.image])
            raise RuntimeError(
                f"Docker image {self.image!r} is not available locally.\n"
                f"{_IMAGE_DOWNLOAD_LICENSE_NOTICE}\n"
                f"Download it with: {command}\nThen retry."
            )
        raise RuntimeError(
            f"Could not inspect Docker image {self.image!r}: "
            f"{detail or f'docker exited with status {result.returncode}'}"
        )

    def check_image_update(self) -> str | None:
        """Return a warning when the configured tag differs from the local image."""
        registry_reference = self.image.split("@", 1)[0]
        configured_digest = self.image.rsplit("@", 1)[1] if "@" in self.image else None
        if configured_digest and not self._has_tag(registry_reference):
            return self._image_update_warning(
                f"Cannot check for an update to digest-only image {self.image!r}; "
                "specify a tag as well."
            )

        if configured_digest:
            local_digests = {configured_digest}
        else:
            try:
                local_result = self._run_command(
                    [
                        "docker",
                        "image",
                        "inspect",
                        "--format={{json .RepoDigests}}",
                        self.image,
                    ],
                    capture=True,
                )
            except OSError as exc:
                return self._image_update_warning(
                    f"Could not check the local digest for {self.image!r}: {exc}"
                )
            if local_result.returncode != 0:
                detail = local_result.stderr.strip()
                return self._image_update_warning(
                    f"Could not check the local digest for {self.image!r}: "
                    f"{detail or f'docker exited with status {local_result.returncode}'}"
                )
            try:
                repo_digests = json.loads(local_result.stdout)
            except json.JSONDecodeError as exc:
                return self._image_update_warning(
                    f"Could not parse the local digest for {self.image!r}: {exc}"
                )
            if not isinstance(repo_digests, list):
                return self._image_update_warning(
                    f"Could not determine the local digest for {self.image!r}."
                )
            repository = self._image_repository(registry_reference)
            local_digests = {
                digest.rsplit("@", 1)[1]
                for digest in cast(list[object], repo_digests)
                if isinstance(digest, str)
                and "@" in digest
                and self._image_repository(digest) == repository
            }
            if not local_digests:
                return self._image_update_warning(
                    f"Could not determine the local registry digest for "
                    f"{self.image!r}."
                )

        try:
            remote_result = self._run_command(
                [
                    "docker",
                    "buildx",
                    "imagetools",
                    "inspect",
                    "--format={{json .Manifest}}",
                    registry_reference,
                ],
                capture=True,
            )
        except OSError as exc:
            return self._image_update_warning(
                f"Could not check the registry for {self.image!r}: {exc}"
            )
        if remote_result.returncode != 0:
            detail = remote_result.stderr.strip()
            return self._image_update_warning(
                f"Could not check the registry for {self.image!r}: "
                f"{detail or f'docker exited with status {remote_result.returncode}'}"
            )
        try:
            remote_digests = self._manifest_digests(remote_result.stdout)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            return self._image_update_warning(
                f"Could not parse the registry digest for {self.image!r}: {exc}"
            )
        if not remote_digests:
            return self._image_update_warning(
                f"Could not determine the registry digest for {self.image!r}."
            )
        if not local_digests.intersection(remote_digests):
            remote_digest = next(iter(remote_digests))
            created_details = self._registry_image_created(
                f"{registry_reference}@{remote_digest}"
            )
            new_reference = (
                f"{registry_reference}@{remote_digest}"
                if configured_digest
                else registry_reference
            )
            pull_command = shlex.join(["docker", "pull", new_reference])
            pin_details = (
                f"\nUpdate the configured image reference to: {new_reference}"
                if configured_digest
                else ""
            )
            return self._image_update_warning(
                f"The registry digest for {self.image!r} differs from the local "
                "image. Review the available image update; nothing was downloaded."
                f"\n{created_details}"
                f"\n{_IMAGE_DOWNLOAD_LICENSE_NOTICE}"
                f"\nDownload command: {pull_command}{pin_details}"
                "\nRecreate existing containers to use the updated image."
            )
        return None

    def check_newer_image_tags(self, *, include_digests: bool = False) -> str | None:
        """Find tags published after the configured tag in supported registries."""
        self.newer_tag_filters = []
        reference = self.image.split("@", 1)[0]
        if "@" in self.image and not self._has_tag(reference):
            return self._image_update_warning(
                f"Cannot compare newer tags for digest-only image {self.image!r}."
            )
        tag = reference.rsplit("/", 1)[-1].rsplit(":", 1)[-1]
        if not self._has_tag(reference):
            tag = "latest"
        repository = self._image_repository(reference)
        try:
            if repository.startswith("docker.io/"):
                tags = self._docker_hub_tags(repository.removeprefix("docker.io/"))
            elif repository.startswith("nvcr.io/"):
                tags = self._ngc_tags(repository.removeprefix("nvcr.io/"))
            else:
                raise ValueError(f"tag discovery is not supported for {repository!r}")
            baseline = next((date for name, date in tags if name == tag), None)
            if baseline is None:
                raise ValueError(f"configured tag {tag!r} was not found")
            family = self._tag_family_pattern(repository, tag)
            self.newer_tag_filters = [
                f"same tag family (pattern: {family.pattern})",
                f"published after {tag!r}",
                "nightly tags excluded",
            ]
            newer = sorted(
                (
                    (name, date)
                    for name, date in tags
                    if name != tag
                    and date > baseline
                    and family.fullmatch(name)
                    and not re.search(
                        r"(?:^|[-_.])nightly(?:$|[-_.])", name, re.IGNORECASE
                    )
                ),
                key=lambda item: (item[1], item[0]),
                reverse=True,
            )
        except (OSError, URLError, ValueError, json.JSONDecodeError) as exc:
            return self._image_update_warning(
                f"Could not check newer tags for {self.image!r}: {exc}"
            )
        if not newer:
            return None

        try:
            platform = self._docker_platform()
            self.newer_tag_filters.append(
                f"supports Docker platform {platform[0]}/{platform[1]}"
            )
            candidates: list[tuple[str, datetime, str]] = []
            for name, date in newer:
                tag_reference = f"{repository}:{name}"
                digest, platforms = self._registry_tag_platforms(tag_reference)
                if platform in platforms:
                    candidates.append((name, date, digest))
        except (RuntimeError, ValueError) as exc:
            return self._image_update_warning(
                f"Could not check newer tags for {self.image!r}: {exc}"
            )
        if not candidates:
            return None

        width = max(len("Tag"), *(len(name) for name, _, _ in candidates))
        lines = [
            f"Newer tags for {self.image!r} (published after {tag!r}; "
            "model and driver compatibility not checked):",
            (
                f"          {'Tag':<{width}}  {'Published (UTC)':<25}  "
                "Download command"
                if include_digests
                else f"          {'Tag':<{width}}  Published (UTC)"
            ),
        ]
        if include_digests:
            lines.insert(1, _IMAGE_DOWNLOAD_LICENSE_NOTICE)
        for index, (name, date, digest) in enumerate(candidates):
            published = date.astimezone(timezone.utc).isoformat(timespec="seconds")
            marker = "LATEST  " if index == 0 else "        "
            row = f"  {marker}{name:<{width}}  {published:<25}"
            if include_digests:
                tag_reference = f"{repository}:{name}"
                pull = shlex.join(["docker", "pull", f"{tag_reference}@{digest}"])
                row += f"  {pull}"
            lines.append(row)
        lines.append(
            "Review compatibility and pin the selected image digest before use; "
            "recreate existing containers to apply it."
        )
        return self._image_update_warning("\n".join(lines))

    @staticmethod
    def _tag_family_pattern(repository: str, tag: str) -> re.Pattern[str]:
        if repository == "docker.io/vllm/vllm-openai" and re.fullmatch(
            r"qwen4(?:-(?:arm64|x86_64)-cu[0-9]+)?", tag
        ):
            return re.compile(r"qwen4(?:-(?:arm64|x86_64)-cu[0-9]+)?")
        if repository == "nvcr.io/nvidia/vllm" and re.fullmatch(
            r"[0-9]{2}\.[0-9]{2}(?:\.(?:pre|post)[0-9]+)?-py3", tag
        ):
            return re.compile(r"[0-9]{2}\.[0-9]{2}(?:\.(?:pre|post)[0-9]+)?-py3")
        raise ValueError(
            f"cannot safely determine the tag family for {repository}:{tag}"
        )

    def _docker_platform(self) -> tuple[str, str]:
        try:
            result = self._run_command(
                ["docker", "info", "--format={{.OSType}}/{{.Architecture}}"],
                capture=True,
            )
        except OSError as exc:
            raise RuntimeError(f"could not determine Docker platform: {exc}") from exc
        if result.returncode != 0:
            raise RuntimeError(
                "could not determine Docker platform: "
                f"{result.stderr.strip() or f'docker exited with status {result.returncode}'}"
            )
        parts = result.stdout.strip().lower().split("/")
        if len(parts) != 2 or not all(parts):
            raise ValueError("Docker returned an invalid server platform")
        architecture = {"aarch64": "arm64", "x86_64": "amd64"}.get(parts[1], parts[1])
        return parts[0], architecture

    @staticmethod
    def _read_registry_json(url: str) -> object:
        with urlopen(url, timeout=15) as response:
            data = response.read(4 * 1024 * 1024 + 1)
        if len(data) > 4 * 1024 * 1024:
            raise ValueError("registry response exceeded 4 MiB")
        return json.loads(data)

    @staticmethod
    def _tag_records(
        items: object, *, name_field: str, date_field: str
    ) -> list[tuple[str, datetime]]:
        if not isinstance(items, list):
            raise ValueError("registry tag list is missing or invalid")
        result: list[tuple[str, datetime]] = []
        for item in cast(list[object], items):
            if not isinstance(item, dict):
                raise ValueError("registry tag entry is invalid")
            entry = cast(dict[str, object], item)
            name, timestamp = entry.get(name_field), entry.get(date_field)
            if (
                not isinstance(name, str)
                or not re.fullmatch(r"[\w][\w.-]{0,127}", name, re.ASCII)
                or not isinstance(timestamp, str)
            ):
                raise ValueError("registry tag name or publication date is missing")
            date = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            if date.tzinfo is None:
                raise ValueError(
                    f"registry publication date for {name!r} has no timezone"
                )
            result.append((name, date))
        return result

    def _ngc_tags(self, repository: str) -> list[tuple[str, datetime]]:
        path = "/".join(quote(part, safe="") for part in repository.split("/"))
        payload = self._read_registry_json(
            f"https://api.ngc.nvidia.com/v2/repos/{path}/images"
        )
        if not isinstance(payload, dict):
            raise ValueError("NVIDIA registry returned invalid metadata")
        payload = cast(dict[str, object], payload)
        return self._tag_records(
            payload.get("images"), name_field="tag", date_field="pushedDate"
        )

    def _docker_hub_tags(self, repository: str) -> list[tuple[str, datetime]]:
        parts = repository.split("/")
        if len(parts) != 2:
            raise ValueError(f"invalid Docker Hub repository {repository!r}")
        path = "/".join(quote(part, safe="") for part in parts)
        api_path = f"/v2/namespaces/{path.split('/')[0]}/repositories/{path.split('/')[1]}/tags"
        url: str | None = f"https://hub.docker.com{api_path}?page_size=100"
        seen: set[str] = set()
        tags: list[tuple[str, datetime]] = []
        while url is not None:
            parsed = urlparse(url)
            if (
                parsed.scheme != "https"
                or parsed.netloc != "hub.docker.com"
                or parsed.path.rstrip("/") != api_path
                or url in seen
            ):
                raise ValueError("invalid Docker Hub pagination link")
            seen.add(url)
            payload = self._read_registry_json(url)
            if not isinstance(payload, dict):
                raise ValueError("Docker Hub returned invalid metadata")
            payload = cast(dict[str, object], payload)
            tags.extend(
                self._tag_records(
                    payload.get("results"),
                    name_field="name",
                    date_field="tag_last_pushed",
                )
            )
            next_url = payload.get("next")
            if next_url is not None and not isinstance(next_url, str):
                raise ValueError("Docker Hub returned invalid pagination metadata")
            url = next_url
        return tags

    def _registry_image_created(self, reference: str) -> str:
        """Return the registry image-config creation time or an explanatory error."""
        try:
            result = self._run_command(
                [
                    "docker",
                    "buildx",
                    "imagetools",
                    "inspect",
                    "--format={{json .Image}}",
                    reference,
                ],
                capture=True,
            )
        except OSError as exc:
            return f"New image creation date unavailable: {exc}"
        if result.returncode != 0:
            detail = result.stderr.strip()
            return (
                "New image creation date unavailable: "
                f"{detail or f'docker exited with status {result.returncode}'}"
            )
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            return (
                f"New image creation date unavailable: invalid registry metadata: {exc}"
            )
        if not isinstance(payload, dict):
            return "New image creation date unavailable: registry metadata is not an object"
        data = cast(dict[str, object], payload)
        created = data.get("created")
        if isinstance(created, str) and created:
            return f"New image created: {created}"
        platforms = [
            (platform, cast(dict[str, object], metadata).get("created"))
            for platform, metadata in data.items()
            if isinstance(metadata, dict)
        ]
        dates = [
            (platform, timestamp)
            for platform, timestamp in platforms
            if isinstance(timestamp, str) and timestamp
        ]
        if dates:
            width = max(len(platform) for platform, _ in dates)
            return "New image created by platform:\n" + "\n".join(
                f"  {platform:<{width}}  {timestamp}" for platform, timestamp in dates
            )
        return "New image creation date unavailable: no creation timestamps in registry metadata"

    @staticmethod
    def _has_tag(reference: str) -> bool:
        return ":" in reference.rsplit("/", 1)[-1]

    @staticmethod
    def _image_repository(reference: str) -> str:
        repository = reference.split("@", 1)[0]
        last_component = repository.rsplit("/", 1)[-1]
        if ":" in last_component:
            repository = repository.rsplit(":", 1)[0]
        first_component = repository.split("/", 1)[0]
        if (
            first_component != "localhost"
            and "." not in first_component
            and ":" not in first_component
        ):
            repository = (
                f"docker.io/library/{repository}"
                if "/" not in repository
                else f"docker.io/{repository}"
            )
        return repository

    @staticmethod
    def _manifest_digests(output: str) -> set[str]:
        payload: object = json.loads(output)
        if isinstance(payload, dict):
            digest = cast(dict[str, object], payload).get("digest")
            if isinstance(digest, str) and digest:
                return {digest}
        return set()

    def _registry_tag_platforms(
        self, reference: str
    ) -> tuple[str, set[tuple[str, str]]]:
        try:
            result = self._run_command(
                [
                    "docker",
                    "buildx",
                    "imagetools",
                    "inspect",
                    "--format={{json .Manifest}}",
                    reference,
                ],
                capture=True,
            )
        except OSError as exc:
            raise RuntimeError(f"could not inspect {reference!r}: {exc}") from exc
        if result.returncode != 0:
            detail = result.stderr.strip()
            raise RuntimeError(
                f"could not inspect {reference!r}: "
                f"{detail or f'docker exited with status {result.returncode}'}"
            )
        try:
            digests = self._manifest_digests(result.stdout)
            manifest: object = json.loads(result.stdout)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid registry manifest for {reference!r}: {exc}"
            ) from exc
        if len(digests) != 1:
            raise ValueError(f"registry manifest digest is missing for {reference!r}")
        digest = next(iter(digests))
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError(f"invalid SHA-256 digest for {reference!r}")
        if not isinstance(manifest, dict):
            raise ValueError(f"invalid registry manifest for {reference!r}")
        entries = cast(dict[str, object], manifest).get("manifests")
        platforms: set[tuple[str, str]] = set()
        if isinstance(entries, list):
            for entry in cast(list[object], entries):
                if not isinstance(entry, dict):
                    raise ValueError(f"invalid platform metadata for {reference!r}")
                platform = cast(dict[str, object], entry).get("platform")
                if isinstance(platform, dict):
                    data = cast(dict[str, object], platform)
                    os_name, architecture = data.get("os"), data.get("architecture")
                    if isinstance(os_name, str) and isinstance(architecture, str):
                        platforms.add((os_name.lower(), architecture.lower()))
        elif entries is None:
            pinned = f"{reference}@{digest}"
            try:
                result = self._run_command(
                    [
                        "docker",
                        "buildx",
                        "imagetools",
                        "inspect",
                        "--format={{json .Image}}",
                        pinned,
                    ],
                    capture=True,
                )
            except OSError as exc:
                raise RuntimeError(
                    f"could not inspect platform for {reference!r}: {exc}"
                ) from exc
            if result.returncode != 0:
                raise RuntimeError(
                    f"could not inspect platform for {reference!r}: "
                    f"{result.stderr.strip() or f'docker exited with status {result.returncode}'}"
                )
            try:
                image: object = json.loads(result.stdout)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid platform metadata for {reference!r}: {exc}"
                ) from exc
            if isinstance(image, dict):
                data = cast(dict[str, object], image)
                os_name, architecture = data.get("os"), data.get("architecture")
                if isinstance(os_name, str) and isinstance(architecture, str):
                    platforms.add((os_name.lower(), architecture.lower()))
        if not platforms:
            raise ValueError(f"platform metadata unavailable for {reference!r}")
        return digest, platforms

    @staticmethod
    def _image_update_warning(message: str) -> str:
        return f"Image update: {message}"

    def check_gpu_memory(
        self,
        model_names: list[str],
        gpu_memory_utilization: float,
        *,
        dry_run: bool = False,
        capacity_only: bool = False,
    ) -> None:
        """Check GPU 0's budget, using shared system memory on GB10."""
        if capacity_only and not dry_run:
            raise ValueError("Capacity-only memory checks require dry-run.")
        target = (
            f"model '{model_names[0]}'"
            if len(model_names) == 1
            else f"{len(model_names)} selected models ({', '.join(model_names)})"
        )
        command = [
            "nvidia-smi",
            "--query-gpu=index,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ]
        result = self._run_command(command, capture=True)
        if result.returncode != 0:
            print(f"ERROR: Could not check available GPU VRAM for {target}.")
            if result.stderr.strip():
                print(result.stderr.strip())
            sys.exit(1)

        gpu_zero: tuple[float, float] | None = None
        memory_name = "GPU VRAM"
        try:
            for line in result.stdout.splitlines():
                fields = [field.strip() for field in line.split(",")]
                if len(fields) != 3:
                    raise ValueError("unexpected nvidia-smi output")
                index = int(fields[0])
                if index != 0:
                    continue
                if any(value in ("N/A", "[N/A]") for value in fields[1:]):
                    gpu_zero = self._gb10_shared_memory()
                    memory_name = "Shared system memory"
                    continue
                free_mb, total_mb = (int(field) for field in fields[1:])
                if total_mb <= 0 or free_mb < 0:
                    raise ValueError("invalid GPU memory values")
                if index == 0:
                    gpu_zero = (free_mb, total_mb)
        except ValueError:
            print("ERROR: Could not parse GPU VRAM reported by nvidia-smi.")
            sys.exit(1)

        if gpu_zero is None:
            print("ERROR: nvidia-smi did not report GPU 0.")
            sys.exit(1)

        free_mb, total_mb = gpu_zero
        required_mb = total_mb * gpu_memory_utilization
        label = " (dry-run)" if dry_run else ""
        memory_details = (
            f"Available: {free_mb:g} MiB ({free_mb / 1024:.2f} GiB); "
            f"required: {required_mb:.0f} MiB ({required_mb / 1024:.2f} GiB) "
            f"({gpu_memory_utilization:.0%} of "
            f"{total_mb:g} MiB ({total_mb / 1024:.2f} GiB))."
        )
        if (total_mb if capacity_only else free_mb) < required_mb:
            capacity_label = " total capacity" if capacity_only else ""
            print(
                f"ERROR: Insufficient {memory_name}{capacity_label} "
                f"for {target}{label}."
            )
            print(f"  GPU 0: {memory_details}")
            sys.exit(1)

        if capacity_only:
            print(
                f"WARNING: {memory_name} capacity check (dry-run) for {target}. "
                f"GPU 0: {memory_details} Containers remain running; available "
                "memory after stopping them cannot be verified. Startup will "
                "check the combined budget after stopping selected backends."
            )
            return

        print(
            f"{memory_name} preflight{label} passed for {target}. "
            f"GPU 0: {memory_details}"
        )

    def _gb10_shared_memory(self) -> tuple[float, float]:
        """Read GB10 shared memory using the same counters as DGX Dashboard."""
        result = self._run_command(
            ["nvidia-smi", "--id=0", "--query-gpu=name", "--format=csv,noheader"],
            capture=True,
        )
        if result.returncode != 0 or result.stdout.strip() != "NVIDIA GB10":
            print(
                "ERROR: GPU 0 memory counters are unavailable; "
                "shared system memory fallback requires NVIDIA GB10."
            )
            if result.stderr.strip():
                print(result.stderr.strip())
            sys.exit(1)

        try:
            values: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if fields and fields[0] in ("MemTotal:", "MemAvailable:"):
                    if len(fields) != 3 or fields[2] != "kB":
                        raise ValueError(f"unexpected memory field: {line}")
                    values[fields[0]] = int(fields[1])
            total_kib = values["MemTotal:"]
            available_kib = values["MemAvailable:"]
            if total_kib <= 0 or not 0 <= available_kib <= total_kib:
                raise ValueError("invalid MemTotal or MemAvailable")
        except (OSError, KeyError, ValueError) as exc:
            print(f"ERROR: Could not read GB10 shared system memory: {exc}")
            sys.exit(1)
        return available_kib / 1024, total_kib / 1024

    def check_nvidia_driver(self, *, dry_run: bool = False) -> None:
        """Probe GPU/image compatibility and fail on confirmed driver mismatch."""
        command = [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--gpus",
            "all",
            "--entrypoint",
            "python3",
            self.image,
            "-c",
            "import sys; sys.exit(0)",
        ]
        result = self._run_command(command, capture=True)
        if result.returncode == 0:
            label = " (dry-run)" if dry_run else ""
            print(f"NVIDIA pre-run compatibility check{label} passed.")
            return

        output_parts = [result.stdout.strip(), result.stderr.strip()]
        output = "\n".join(part for part in output_parts if part)

        print("NVIDIA pre-run compatibility check failed.")
        print(f"Docker image: {self.image}")

        mismatch = extract_nvidia_driver_mismatch(output)
        if mismatch:
            required, detected = mismatch
            print(f"Required NVIDIA driver: >= {required}")
            print(f"Detected NVIDIA driver: {detected}")
            print(
                "ERROR: NVIDIA driver is incompatible with the configured vLLM image."
            )
            print(
                "Startup aborted; select a compatible VLLM_DOCKER_IMAGE "
                "or upgrade the driver."
            )
            sys.exit(1)

        host_driver = self._host_nvidia_driver_version()
        if host_driver:
            print(f"Detected NVIDIA driver: {host_driver}")
        if output:
            print()
            print("Docker/NVIDIA output:")
            print(output)

        print()
        print(
            "Fix by selecting a compatible VLLM_DOCKER_IMAGE tag "
            "or upgrading the host NVIDIA driver."
        )
        print("Could not confirm a driver mismatch; startup will continue.")

    def _host_nvidia_driver_version(self) -> str | None:
        """Read host NVIDIA driver version from nvidia-smi (if available)."""
        result = self._run_command(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture=True,
        )
        if result.returncode != 0:
            return None
        for line in result.stdout.splitlines():
            candidate = line.strip()
            if candidate:
                return candidate
        return None
