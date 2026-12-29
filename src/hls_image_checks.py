"""Image registry availability, update, and tag diagnostics."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from datetime import datetime, timezone
from typing import Protocol, cast
from urllib.error import URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen

IMAGE_DOWNLOAD_LICENSE_NOTICE = (
    "Before downloading, review and accept the image publisher's license terms "
    "and any required access agreement."
)
IMAGE_TAG_CHECK_UNAVAILABLE_PREFIX = "Image tag check: Could not resolve tags"


MAX_REGISTRY_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_GHCR_CANDIDATES = 10

NIGHTLY_TAG = re.compile(r"(?:^|[-_.])nightly(?:$|[-_.])", re.IGNORECASE)

# (tag, publication date); the date is None if the registry does not report it.
PublishedTag = tuple[str, datetime | None]
SemanticVersion = tuple[int, int, int]


class ImageCheckError(RuntimeError):
    """An image check could not be completed; the message explains why."""


class CommandRunner(Protocol):
    """Callable interface used to run checked host and Docker commands."""

    def __call__(
        self,
        command: list[str],
        *,
        capture: bool = True,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]: ...


def command_failure_detail(result: subprocess.CompletedProcess[str]) -> str:
    """Describe a failed Docker command, even if it printed nothing."""
    return result.stderr.strip() or f"docker exited with status {result.returncode}"


def inspect_registry_image(
    command_runner: CommandRunner, reference: str, field: str
) -> subprocess.CompletedProcess[str]:
    """Read one JSON field ("Manifest" or "Image") without pulling the image."""
    return command_runner(
        [
            "docker",
            "buildx",
            "imagetools",
            "inspect",
            f"--format={{{{json .{field}}}}}",
            reference,
        ],
        capture=True,
    )


def _platform_from_metadata(metadata: object) -> tuple[str, str] | None:
    """Return a lowercase (os, architecture) pair, or None if it is incomplete."""
    if not isinstance(metadata, dict):
        return None
    fields = cast(dict[str, object], metadata)
    os_name, architecture = fields.get("os"), fields.get("architecture")
    if not isinstance(os_name, str) or not isinstance(architecture, str):
        return None
    return os_name.lower(), architecture.lower()


class ImageCheckHelpers:
    """Shared image-reference and diagnostic formatting helpers."""

    @staticmethod
    def _has_tag(reference: str) -> bool:
        """Return whether the reference ends in a tag, not only a registry port."""
        return ":" in reference.rsplit("/", 1)[-1]

    @staticmethod
    def _image_repository(reference: str) -> str:
        """Return the full repository name without tag and digest.

        Docker's short names are expanded: ``ubuntu`` is docker.io/library/ubuntu.
        """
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
        """Return the manifest's digest, or an empty set if there is none."""
        payload: object = json.loads(output)
        if isinstance(payload, dict):
            digest = cast(dict[str, object], payload).get("digest")
            if isinstance(digest, str) and digest:
                return {digest}
        return set()

    @staticmethod
    def _image_update_warning(message: str) -> str:
        """Add the prefix by which callers recognize update messages."""
        return f"Image update: {message}"


class ImageUpdateChecker(ImageCheckHelpers):
    """Check local and registry image digests for a configured image."""

    def __init__(self, image: str, command_runner: CommandRunner) -> None:
        self.image = image
        self._run_command = command_runner

    def check_image_update(self) -> str | None:
        """Return a warning when the configured tag differs from the local image."""
        registry_reference = self.image.split("@", 1)[0]
        configured_digest = self.image.rsplit("@", 1)[1] if "@" in self.image else None
        if configured_digest and not self._has_tag(registry_reference):
            return self._image_update_warning(
                f"Cannot check for an update to digest-only image {self.image!r}; "
                "specify a tag as well."
            )

        try:
            local_digests = (
                {configured_digest}
                if configured_digest
                else self._local_digests(registry_reference)
            )
            remote_digests = self._registry_digests(registry_reference)
        except ImageCheckError as exc:
            return self._image_update_warning(str(exc))
        if local_digests.intersection(remote_digests):
            return None

        remote_digest = next(iter(remote_digests))
        pinned_reference = f"{registry_reference}@{remote_digest}"
        created_details = self._registry_image_created(pinned_reference)
        # Keep the user's style: suggest a pinned image only if it was pinned before.
        new_reference = pinned_reference if configured_digest else registry_reference
        pin_details = (
            f"\nUpdate the configured image reference to: {new_reference}"
            if configured_digest
            else ""
        )
        pull_command = shlex.join(["docker", "pull", new_reference])
        return self._image_update_warning(
            f"The registry digest for {self.image!r} differs from the local "
            "image. Review the available image update; nothing was downloaded."
            f"\n{created_details}"
            f"\n{IMAGE_DOWNLOAD_LICENSE_NOTICE}"
            f"\nDownload command: {pull_command}{pin_details}"
            "\nRecreate existing containers to use the updated image."
        )

    def _local_digests(self, registry_reference: str) -> set[str]:
        """Return the registry digests that Docker recorded for the local image."""
        try:
            result = self._run_command(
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
            raise ImageCheckError(
                f"Could not check the local digest for {self.image!r}: {exc}"
            ) from exc
        if result.returncode != 0:
            raise ImageCheckError(
                f"Could not check the local digest for {self.image!r}: "
                f"{command_failure_detail(result)}"
            )
        try:
            repo_digests = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise ImageCheckError(
                f"Could not parse the local digest for {self.image!r}: {exc}"
            ) from exc
        if not isinstance(repo_digests, list):
            raise ImageCheckError(
                f"Could not determine the local digest for {self.image!r}."
            )
        # The same local image may carry digests from several repositories.
        repository = self._image_repository(registry_reference)
        local_digests = {
            digest.rsplit("@", 1)[1]
            for digest in cast(list[object], repo_digests)
            if isinstance(digest, str)
            and "@" in digest
            and self._image_repository(digest) == repository
        }
        if not local_digests:
            raise ImageCheckError(
                f"Could not determine the local registry digest for {self.image!r}."
            )
        return local_digests

    def _registry_digests(self, registry_reference: str) -> set[str]:
        """Return the digest that the registry currently serves for the tag."""
        try:
            result = inspect_registry_image(
                self._run_command, registry_reference, "Manifest"
            )
        except OSError as exc:
            raise ImageCheckError(
                f"Could not check the registry for {self.image!r}: {exc}"
            ) from exc
        if result.returncode != 0:
            raise ImageCheckError(
                f"Could not check the registry for {self.image!r}: "
                f"{command_failure_detail(result)}"
            )
        try:
            remote_digests = self._manifest_digests(result.stdout)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ImageCheckError(
                f"Could not parse the registry digest for {self.image!r}: {exc}"
            ) from exc
        if not remote_digests:
            raise ImageCheckError(
                f"Could not determine the registry digest for {self.image!r}."
            )
        return remote_digests

    def _registry_image_created(self, reference: str) -> str:
        """Return the registry image-config creation time or an explanatory error."""
        try:
            result = inspect_registry_image(self._run_command, reference, "Image")
        except OSError as exc:
            return f"New image creation date unavailable: {exc}"
        if result.returncode != 0:
            return (
                "New image creation date unavailable: "
                f"{command_failure_detail(result)}"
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


class ImageTagChecker(ImageCheckHelpers):
    """Discover platform-compatible semantic and registry tag updates."""

    def __init__(self, image: str, command_runner: CommandRunner) -> None:
        self.image = image
        self._run_command = command_runner
        self.newer_tag_filters: list[str] = []

    def check_newer_image_tags(self, *, include_digests: bool = False) -> str | None:
        """Find tags published after the configured tag in supported registries.

        Returns:
            None if there is nothing newer, else a warning. If the tags could not be
            looked up, the warning explains why.
        """
        self.newer_tag_filters = []
        reference = self.image.split("@", 1)[0]
        if "@" in self.image and not self._has_tag(reference):
            return self._tag_discovery_notice(
                self.image, "the image reference has no tag"
            )
        tag = reference.rsplit("/", 1)[-1].rsplit(":", 1)[-1]
        if not self._has_tag(reference):
            tag = "latest"
        repository = self._image_repository(reference)
        # GHCR reports no publication dates, so its tags are compared by version.
        is_ghcr = repository.startswith("ghcr.io/")
        try:
            newer_tags = (
                self._newer_ghcr_tags(repository, tag)
                if is_ghcr
                else self._newer_dated_tags(repository, tag)
            )
        except (OSError, URLError, ValueError, json.JSONDecodeError) as exc:
            return self._tag_discovery_notice(self.image, str(exc))
        if not newer_tags:
            return None

        try:
            compatible_tags = self._compatible_tags(repository, newer_tags)
        except (RuntimeError, ValueError) as exc:
            return self._tag_discovery_notice(self.image, str(exc))
        if not compatible_tags:
            return None
        text = self._format_newer_tags(
            repository,
            tag,
            compatible_tags,
            show_dates=not is_ghcr,
            include_digests=include_digests,
        )
        return self._image_update_warning(text)

    def _newer_ghcr_tags(self, repository: str, tag: str) -> list[PublishedTag]:
        """Return newer versions with the same major version, highest first."""
        tag_names = self._ghcr_tags(repository)
        configured_version = self._semantic_version(tag)
        if configured_version is None:
            raise ValueError(f"configured tag {tag!r} is not a stable semantic version")
        major = configured_version[0]
        versions: dict[str, SemanticVersion] = {}
        for name in tag_names:
            # Do not mix "v1.2.3" with "1.2.3"; they can be different builds.
            if name.startswith("v") != tag.startswith("v"):
                continue
            version = self._semantic_version(name)
            if version is not None and version[0] == major:
                versions[name] = version
        if tag not in versions:
            raise ValueError(f"configured semantic version {tag!r} was not found")
        newer_names = [
            name for name, version in versions.items() if version > configured_version
        ]
        newer_names.sort(key=lambda name: versions[name], reverse=True)
        self.newer_tag_filters = [
            f"stable semantic versions newer than {tag!r}",
            f"same major version ({major})",
            f"up to the {MAX_GHCR_CANDIDATES} highest versions checked",
        ]
        return [(name, None) for name in newer_names[:MAX_GHCR_CANDIDATES]]

    def _newer_dated_tags(self, repository: str, tag: str) -> list[PublishedTag]:
        """Return comparable tags published after the configured one, newest first."""
        if repository.startswith("docker.io/"):
            published_tags = self._docker_hub_tags(
                repository.removeprefix("docker.io/")
            )
        elif repository.startswith("nvcr.io/"):
            published_tags = self._ngc_tags(repository.removeprefix("nvcr.io/"))
        else:
            raise ValueError(f"tag discovery is not supported for {repository!r}")
        configured_tag_date = next(
            (date for name, date in published_tags if name == tag), None
        )
        if configured_tag_date is None:
            raise ValueError(f"configured tag {tag!r} was not found")
        later_tags = [
            (name, date) for name, date in published_tags if date > configured_tag_date
        ]

        try:
            tag_family = self._tag_family_pattern(repository, tag)
        except ValueError:
            configured_version = self._semantic_version(tag)
            if configured_version is None:
                raise
            return self._newer_versions(tag, configured_version, later_tags)

        self.newer_tag_filters = [
            f"same tag family (pattern: {tag_family.pattern})",
            f"published after {tag!r}",
            "nightly tags excluded",
        ]
        later_tags.sort(key=lambda item: (item[1], item[0]), reverse=True)
        newer_tags: list[PublishedTag] = []
        for name, date in later_tags:
            if name == tag or not tag_family.fullmatch(name):
                continue
            if NIGHTLY_TAG.search(name):
                continue
            newer_tags.append((name, date))
        return newer_tags

    def _newer_versions(
        self,
        tag: str,
        configured_version: SemanticVersion,
        later_tags: list[tuple[str, datetime]],
    ) -> list[PublishedTag]:
        """Return higher versions with the same major version, highest first."""
        major = configured_version[0]
        newer_versions: list[tuple[SemanticVersion, str, datetime]] = []
        for name, date in later_tags:
            version = self._semantic_version(name)
            if (
                version is not None
                and version[0] == major
                and version > configured_version
            ):
                newer_versions.append((version, name, date))
        newer_versions.sort(key=lambda item: item[0], reverse=True)
        self.newer_tag_filters = [
            f"stable semantic versions newer than {tag!r}",
            f"same major version ({major})",
            f"published after {tag!r}",
        ]
        return [(name, date) for _, name, date in newer_versions]

    def _compatible_tags(
        self, repository: str, newer_tags: list[PublishedTag]
    ) -> list[tuple[str, datetime | None, str]]:
        """Keep tags for this machine's platform and add their digests."""
        platform = self._docker_platform()
        self.newer_tag_filters.append(
            f"supports Docker platform {platform[0]}/{platform[1]}"
        )
        compatible_tags: list[tuple[str, datetime | None, str]] = []
        for name, date in newer_tags:
            digest, platforms = self._registry_tag_platforms(f"{repository}:{name}")
            if platform in platforms:
                compatible_tags.append((name, date, digest))
        return compatible_tags

    def _format_newer_tags(
        self,
        repository: str,
        tag: str,
        compatible_tags: list[tuple[str, datetime | None, str]],
        *,
        show_dates: bool,
        include_digests: bool,
    ) -> str:
        """Return a table of newer tags; the first row is marked as the latest."""
        width = max(len("Tag"), *(len(name) for name, _, _ in compatible_tags))
        if show_dates:
            title = (
                f"Newer tags for {self.image!r} (published after {tag!r}; "
                "model and driver compatibility not checked):"
            )
            header = f"          {'Tag':<{width}}  Published (UTC)"
            if include_digests:
                header = (
                    f"          {'Tag':<{width}}  {'Published (UTC)':<25}  "
                    "Download command"
                )
        else:
            title = (
                f"Newer semantic versions for {self.image!r} "
                "(publication time, model, and driver compatibility not checked):"
            )
            header = "          Tag"
            if include_digests:
                header = f"          {'Tag':<{width}}  Download command"
        lines = [title]
        if include_digests:
            lines.append(IMAGE_DOWNLOAD_LICENSE_NOTICE)
        lines.append(header)

        for index, (name, date, digest) in enumerate(compatible_tags):
            marker = "LATEST  " if index == 0 else "        "
            if date is None:
                row = f"  {marker}{name}"
            else:
                published = date.astimezone(timezone.utc).isoformat(timespec="seconds")
                row = f"  {marker}{name:<{width}}  {published:<25}"
            if include_digests:
                pinned_reference = f"{repository}:{name}@{digest}"
                row += f"  {shlex.join(['docker', 'pull', pinned_reference])}"
            lines.append(row)
        lines.append(
            "Review compatibility and pin the selected image digest before use; "
            "recreate existing containers to apply it."
        )
        return "\n".join(lines)

    @staticmethod
    def _tag_family_pattern(repository: str, tag: str) -> re.Pattern[str]:
        """Return a pattern for tags that are variants of the same product line.

        Raises:
            ValueError: If the naming scheme of this repository is not known.
        """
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
        """Return Docker's (os, architecture) in registry notation."""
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
                f"{command_failure_detail(result)}"
            )
        parts = result.stdout.strip().lower().split("/")
        if len(parts) != 2 or not all(parts):
            raise ValueError("Docker returned an invalid server platform")
        architecture = {"aarch64": "arm64", "x86_64": "amd64"}.get(parts[1], parts[1])
        return parts[0], architecture

    @staticmethod
    def _read_registry_json(
        url: str, *, headers: dict[str, str] | None = None
    ) -> object:
        """Download and parse a JSON response of limited size."""
        request = Request(url, headers=headers) if headers else url
        with urlopen(request, timeout=15) as response:
            # Read one extra byte to detect a response above the limit.
            data = response.read(MAX_REGISTRY_RESPONSE_BYTES + 1)
        if len(data) > MAX_REGISTRY_RESPONSE_BYTES:
            raise ValueError("registry response exceeded 4 MiB")
        return json.loads(data)

    @staticmethod
    def _tag_records(
        items: object, *, name_field: str, date_field: str
    ) -> list[tuple[str, datetime]]:
        """Validate registry entries and return (tag, publication date)."""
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
        """Return all tags from NVIDIA's registry."""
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
        """Return all tags from Docker Hub, following its pages.

        Page links come from the response, so each is checked before it is used.
        """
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

    def _ghcr_tags(self, repository: str) -> list[str]:
        """Return tag names from GitHub's registry, using an anonymous token."""
        path = repository.removeprefix("ghcr.io/")
        parts = path.split("/")
        if len(parts) < 2 or any(
            not re.fullmatch(r"[A-Za-z0-9._-]+", part, re.ASCII) or part in (".", "..")
            for part in parts
        ):
            raise ValueError(f"invalid GHCR repository {repository!r}")
        token_url = "https://ghcr.io/token?" + urlencode(
            {"service": "ghcr.io", "scope": f"repository:{path}:pull"}
        )
        token_payload = self._read_registry_json(token_url)
        if not isinstance(token_payload, dict):
            raise ValueError("GHCR returned invalid authorization metadata")
        token_data = cast(dict[str, object], token_payload)
        token = token_data.get("token", token_data.get("access_token"))
        if not isinstance(token, str) or not token:
            raise ValueError("GHCR authorization token is missing")

        encoded_path = "/".join(quote(part, safe="") for part in parts)
        tags_url = f"https://ghcr.io/v2/{encoded_path}/tags/list?n=1000"
        payload = self._read_registry_json(
            tags_url,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
            },
        )
        if not isinstance(payload, dict):
            raise ValueError("GHCR returned invalid tag metadata")
        raw_tags = cast(dict[str, object], payload).get("tags")
        if not isinstance(raw_tags, list):
            raise ValueError("GHCR tag list is missing or invalid")
        if len(raw_tags) >= 1000:
            raise ValueError("GHCR returned too many tags to check safely")
        tags: list[str] = []
        for raw_tag in cast(list[object], raw_tags):
            if not isinstance(raw_tag, str) or not re.fullmatch(
                r"[\w][\w.-]{0,127}", raw_tag, re.ASCII
            ):
                raise ValueError("GHCR returned an invalid tag name")
            tags.append(raw_tag)
        return tags

    @staticmethod
    def _semantic_version(tag: str) -> SemanticVersion | None:
        """Parse 1.2.3 or v1.2.3; return None for pre-releases and others."""
        match = re.fullmatch(
            r"v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)",
            tag,
            re.ASCII,
        )
        if match is None:
            return None
        return int(match.group(1)), int(match.group(2)), int(match.group(3))

    def _registry_tag_platforms(
        self, reference: str
    ) -> tuple[str, set[tuple[str, str]]]:
        """Return the tag's digest and all platforms that it supports.

        Raises:
            RuntimeError: If the registry cannot be reached.
            ValueError: If its response is incomplete.
        """
        try:
            result = inspect_registry_image(self._run_command, reference, "Manifest")
        except OSError as exc:
            raise RuntimeError(f"could not inspect {reference!r}: {exc}") from exc
        if result.returncode != 0:
            raise RuntimeError(
                f"could not inspect {reference!r}: "
                f"{command_failure_detail(result)}"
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
                platform = _platform_from_metadata(
                    cast(dict[str, object], entry).get("platform")
                )
                if platform is not None:
                    platforms.add(platform)
        elif entries is None:
            # No list of manifests: the tag holds a single-platform image.
            platform = self._single_image_platform(reference, digest)
            if platform is not None:
                platforms.add(platform)
        if not platforms:
            raise ValueError(f"platform metadata unavailable for {reference!r}")
        return digest, platforms

    def _single_image_platform(
        self, reference: str, digest: str
    ) -> tuple[str, str] | None:
        """Read the platform from the configuration of a single-platform image."""
        try:
            result = inspect_registry_image(
                self._run_command, f"{reference}@{digest}", "Image"
            )
        except OSError as exc:
            raise RuntimeError(
                f"could not inspect platform for {reference!r}: {exc}"
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(
                f"could not inspect platform for {reference!r}: "
                f"{command_failure_detail(result)}"
            )
        try:
            image: object = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"invalid platform metadata for {reference!r}: {exc}"
            ) from exc
        return _platform_from_metadata(image)

    @staticmethod
    def _tag_discovery_notice(image: str, reason: str) -> str:
        """Explain why no newer tags can be suggested."""
        return (
            f"{IMAGE_TAG_CHECK_UNAVAILABLE_PREFIX} for {image!r}: {reason}.\n"
            "No newer-tag suggestions are available."
        )
