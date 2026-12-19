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


class CommandRunner(Protocol):
    """Callable interface used to run checked host and Docker commands."""

    def __call__(
        self,
        command: list[str],
        *,
        capture: bool = True,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]: ...


class ImageCheckHelpers:
    """Shared image-reference and diagnostic formatting helpers."""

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

    @staticmethod
    def _image_update_warning(message: str) -> str:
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
                f"\n{IMAGE_DOWNLOAD_LICENSE_NOTICE}"
                f"\nDownload command: {pull_command}{pin_details}"
                "\nRecreate existing containers to use the updated image."
            )
        return None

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


class ImageTagChecker(ImageCheckHelpers):
    """Discover platform-compatible semantic and registry tag updates."""

    def __init__(self, image: str, command_runner: CommandRunner) -> None:
        self.image = image
        self._run_command = command_runner
        self.newer_tag_filters: list[str] = []

    def check_newer_image_tags(self, *, include_digests: bool = False) -> str | None:
        """Find tags published after the configured tag in supported registries."""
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
        semantic_version = self._semantic_version(tag)
        version_ordered = False
        semantic_sort = False
        try:
            if repository.startswith("ghcr.io/"):
                ghcr_tags = self._ghcr_tags(repository)
                if semantic_version is None:
                    raise ValueError(
                        f"configured tag {tag!r} is not a stable semantic version"
                    )
                major, minor, patch = semantic_version
                versions = {
                    name: version
                    for name in ghcr_tags
                    if name.startswith("v") == tag.startswith("v")
                    and (version := self._semantic_version(name)) is not None
                    and version[0] == major
                }
                if tag not in versions:
                    raise ValueError(
                        f"configured semantic version {tag!r} was not found"
                    )
                newer_names = sorted(
                    (
                        name
                        for name, version in versions.items()
                        if version > (major, minor, patch)
                    ),
                    key=lambda name: versions[name],
                    reverse=True,
                )
                newer = [(name, None) for name in newer_names[:10]]
                self.newer_tag_filters = [
                    f"stable semantic versions newer than {tag!r}",
                    f"same major version ({major})",
                    "up to the 10 highest versions checked",
                ]
                version_ordered = True
                semantic_sort = True
            elif repository.startswith("docker.io/"):
                tags = self._docker_hub_tags(repository.removeprefix("docker.io/"))
            elif repository.startswith("nvcr.io/"):
                tags = self._ngc_tags(repository.removeprefix("nvcr.io/"))
            else:
                raise ValueError(f"tag discovery is not supported for {repository!r}")
            if not repository.startswith("ghcr.io/"):
                baseline = next((date for name, date in tags if name == tag), None)
                if baseline is None:
                    raise ValueError(f"configured tag {tag!r} was not found")
                try:
                    family = self._tag_family_pattern(repository, tag)
                except ValueError:
                    if semantic_version is None:
                        raise
                    major, minor, patch = semantic_version
                    newer = [
                        (name, date)
                        for name, date in tags
                        if date > baseline
                        and (candidate := self._semantic_version(name)) is not None
                        and candidate[0] == major
                        and candidate > (major, minor, patch)
                    ]
                    self.newer_tag_filters = [
                        f"stable semantic versions newer than {tag!r}",
                        f"same major version ({major})",
                        f"published after {tag!r}",
                    ]
                    semantic_sort = True
                else:
                    self.newer_tag_filters = [
                        f"same tag family (pattern: {family.pattern})",
                        f"published after {tag!r}",
                        "nightly tags excluded",
                    ]
                    newer = [
                        (name, date)
                        for name, date in tags
                        if name != tag
                        and date > baseline
                        and family.fullmatch(name)
                        and not re.search(
                            r"(?:^|[-_.])nightly(?:$|[-_.])", name, re.IGNORECASE
                        )
                    ]
                if semantic_sort:
                    newer.sort(
                        key=lambda item: self._semantic_version(item[0]) or (0, 0, 0),
                        reverse=True,
                    )
                else:
                    newer.sort(key=lambda item: (item[1], item[0]), reverse=True)
        except (OSError, URLError, ValueError, json.JSONDecodeError) as exc:
            return self._tag_discovery_notice(self.image, str(exc))
        if not newer:
            return None

        try:
            platform = self._docker_platform()
            self.newer_tag_filters.append(
                f"supports Docker platform {platform[0]}/{platform[1]}"
            )
            candidates: list[tuple[str, datetime | None, str]] = []
            for name, date in newer:
                tag_reference = f"{repository}:{name}"
                digest, platforms = self._registry_tag_platforms(tag_reference)
                if platform in platforms:
                    candidates.append((name, date, digest))
        except (RuntimeError, ValueError) as exc:
            return self._tag_discovery_notice(self.image, str(exc))
        if not candidates:
            return None

        width = max(len("Tag"), *(len(name) for name, _, _ in candidates))
        if version_ordered:
            lines = [
                f"Newer semantic versions for {self.image!r} "
                "(publication time, model, and driver compatibility not checked):",
                (
                    f"          {'Tag':<{width}}  Download command"
                    if include_digests
                    else f"          Tag"
                ),
            ]
        else:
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
            lines.insert(1, IMAGE_DOWNLOAD_LICENSE_NOTICE)
        for index, (name, date, digest) in enumerate(candidates):
            marker = "LATEST  " if index == 0 else "        "
            if version_ordered:
                row = f"  {marker}{name}"
            else:
                assert date is not None
                published = date.astimezone(timezone.utc).isoformat(timespec="seconds")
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
    def _read_registry_json(
        url: str, *, headers: dict[str, str] | None = None
    ) -> object:
        request = Request(url, headers=headers) if headers else url
        with urlopen(request, timeout=15) as response:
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

    def _ghcr_tags(self, repository: str) -> list[str]:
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
            raise ValueError("urned invalid authorization metadata")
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
    def _semantic_version(tag: str) -> tuple[int, int, int] | None:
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
    def _tag_discovery_notice(image: str, reason: str) -> str:
        return (
            f"{IMAGE_TAG_CHECK_UNAVAILABLE_PREFIX} for {image!r}: {reason}.\n"
            "No newer-tag suggestions are available."
        )
