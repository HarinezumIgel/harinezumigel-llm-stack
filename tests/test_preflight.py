#!/usr/bin/env python3
"""Memory preflight regression tests without Docker or GPU side effects."""

import io
import json
import subprocess
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from unittest.mock import Mock, patch

from test_harinezumigel_llm_stack import harinezumigel_llm_stack as app
import hls_terminal


class TestImagePreflight(unittest.TestCase):
    def test_missing_image_explains_manual_pull(self):
        runner = Mock(
            return_value=subprocess.CompletedProcess(
                [], 1, "", "Error: No such image: registry/example:tag"
            )
        )
        checks = app.PreflightChecks("registry/example:tag", runner)
        with self.assertRaisesRegex(RuntimeError, "docker pull registry/example:tag"):
            checks.check_image_available()
        runner.assert_called_once_with(
            ["docker", "image", "inspect", "registry/example:tag"], capture=True
        )

    def test_inspection_failure_is_not_reported_as_missing_image(self):
        runner = Mock(
            return_value=subprocess.CompletedProcess([], 1, "", "daemon unavailable")
        )
        checks = app.PreflightChecks("registry/example:tag", runner)
        with self.assertRaisesRegex(RuntimeError, "daemon unavailable") as error:
            checks.check_image_available()
        self.assertNotIn("docker pull", str(error.exception))

    def test_missing_docker_command_is_reported(self):
        runner = Mock(side_effect=FileNotFoundError("docker not found"))
        with self.assertRaisesRegex(RuntimeError, "docker not found"):
            app.PreflightChecks("registry/example:tag", runner).check_image_available()

    def test_present_image_passes(self):
        runner = Mock(return_value=subprocess.CompletedProcess([], 0, "[]", ""))
        app.PreflightChecks("registry/example:tag", runner).check_image_available()

    def test_image_inspection_can_return_local_id_and_reject_invalid_output(self):
        image_id = f"sha256:{'a' * 64}"
        runner = Mock(
            return_value=subprocess.CompletedProcess([], 0, image_id + "\n", "")
        )
        checks = app.PreflightChecks("registry/example:tag", runner)
        self.assertEqual(checks.check_image_available(include_id=True), image_id)
        runner.assert_called_once_with(
            ["docker", "image", "inspect", "--format={{.Id}}", "registry/example:tag"],
            capture=True,
        )
        runner.return_value = subprocess.CompletedProcess([], 0, "", "")
        with self.assertRaisesRegex(RuntimeError, "invalid image ID"):
            checks.check_image_available(include_id=True)

    def test_registry_digest_change_warns_in_yellow_without_failing(self):
        runner = Mock(
            side_effect=[
                subprocess.CompletedProcess(
                    [],
                    0,
                    '["docker.io/vllm/example@sha256:local"]',
                    "",
                ),
                subprocess.CompletedProcess(
                    [],
                    0,
                    '{"digest":"sha256:remote"}',
                    "",
                ),
                subprocess.CompletedProcess(
                    [],
                    0,
                    '{"created":"2026-12-06T14:00:00Z"}',
                    "",
                ),
            ]
        )
        checks = app.PreflightChecks("docker.io/vllm/example:tag", runner)
        output = io.StringIO()
        with (
            patch.dict("os.environ", {"TERM": "xterm-256color"}, clear=True),
            patch.object(output, "isatty", return_value=True),
            redirect_stdout(output),
        ):
            warning = checks.check_image_update()
            styled = hls_terminal.style_status_line(f"WARNING: {warning}")
        self.assertIsNotNone(warning)
        self.assertIn("\033[33mWARNING:", styled)
        self.assertIn("differs from the local image", styled)
        self.assertIn("New image created: 2026-12-06T14:00:00Z", warning)
        self.assertIn(
            "Download command: docker pull docker.io/vllm/example:tag", warning
        )

    def test_pinned_tag_checks_its_tag_and_suppresses_warning_when_current(self):
        runner = Mock(
            return_value=subprocess.CompletedProcess(
                [],
                0,
                '{"digest":"sha256:pinned"}',
                "",
            )
        )
        checks = app.PreflightChecks("nvcr.io/nvidia/vllm:tag@sha256:pinned", runner)
        warning = checks.check_image_update()
        runner.assert_called_once_with(
            [
                "docker",
                "buildx",
                "imagetools",
                "inspect",
                "--format={{json .Manifest}}",
                "nvcr.io/nvidia/vllm:tag",
            ],
            capture=True,
        )
        self.assertIsNone(warning)

    def test_registry_failure_warns_but_does_not_fail_preflight(self):
        runner = Mock(
            side_effect=[
                subprocess.CompletedProcess(
                    [], 0, '["docker.io/vllm/example@sha256:local"]', ""
                ),
                subprocess.CompletedProcess([], 1, "", "registry unavailable"),
            ]
        )
        checks = app.PreflightChecks("docker.io/vllm/example:tag", runner)
        warning = checks.check_image_update()
        self.assertIsNotNone(warning)
        self.assertIn("registry unavailable", warning)

    def test_pinned_update_shows_pull_and_new_reference_with_platform_dates(self):
        image = "nvcr.io/nvidia/vllm:tag@sha256:old"
        runner = Mock(
            side_effect=[
                subprocess.CompletedProcess(
                    [], 0, '{"digest":"sha256:new","manifests":[]}', ""
                ),
                subprocess.CompletedProcess(
                    [],
                    0,
                    '{"linux/arm64":{"created":"2026-12-01T00:00:00Z"},'
                    '"linux/amd64":{"created":"2026-12-02T00:00:00Z"}}',
                    "",
                ),
            ]
        )
        warning = app.PreflightChecks(image, runner).check_image_update()
        self.assertIsNotNone(warning)
        self.assertIn("linux/arm64  2026-12-01T00:00:00Z", warning)
        self.assertIn("linux/amd64  2026-12-02T00:00:00Z", warning)
        self.assertIn("docker pull nvcr.io/nvidia/vllm:tag@sha256:new", warning)
        self.assertIn(
            "Update the configured image reference to: "
            "nvcr.io/nvidia/vllm:tag@sha256:new",
            warning,
        )

    def test_missing_creation_date_is_explained(self):
        runner = Mock(
            side_effect=[
                subprocess.CompletedProcess([], 0, '{"digest":"sha256:new"}', ""),
                subprocess.CompletedProcess([], 0, "{}", ""),
            ]
        )
        warning = app.PreflightChecks(
            "nvcr.io/nvidia/vllm:tag@sha256:old", runner
        ).check_image_update()
        self.assertIsNotNone(warning)
        self.assertIn("New image creation date unavailable:", warning)
        self.assertIn("docker pull nvcr.io/nvidia/vllm:tag@sha256:new", warning)

    def test_ngc_newer_tags_use_publication_time_and_explicit_pull_commands(self):
        response = {
            "images": [
                {"tag": "26.01-py3", "pushedDate": "2026-01-01T00:00:00Z"},
                {"tag": "26.02-py3", "pushedDate": "2026-02-01T00:00:00Z"},
                {"tag": "26.03-py3", "pushedDate": "2026-03-01T02:00:00+02:00"},
            ]
        }
        digest = f"sha256:{'a' * 64}"
        checks = app.PreflightChecks("nvcr.io/nvidia/vllm:26.02-py3@sha256:x", Mock())
        with (
            patch.object(checks._tag_checker, "_read_registry_json", return_value=response) as read,
            patch.object(checks._tag_checker, "_docker_platform", return_value=("linux", "arm64")),
            patch.object(
                checks._tag_checker,
                "_registry_tag_platforms",
                return_value=(digest, {("linux", "arm64")}),
            ) as inspect,
        ):
            warning = checks.check_newer_image_tags(include_digests=True)
        read.assert_called_once_with(
            "https://api.ngc.nvidia.com/v2/repos/nvidia/vllm/images"
        )
        self.assertIsNotNone(warning)
        self.assertIn("2026-03-01T00:00:00+00:00", warning)
        self.assertIn(f"docker pull nvcr.io/nvidia/vllm:26.03-py3@{digest}", warning)
        self.assertIn("LATEST  26.03-py3", warning)
        self.assertIn("compatibility not checked", warning)
        self.assertNotIn("docker pull nvcr.io/nvidia/vllm:26.01-py3", warning)
        inspect.assert_called_once_with("nvcr.io/nvidia/vllm:26.03-py3")

    def test_docker_hub_pagination_finds_baseline_and_all_later_tags(self):
        path = "https://hub.docker.com/v2/namespaces/vllm/repositories/vllm-openai/tags"
        pages = [
            {
                "results": [
                    {
                        "name": "qwen4-arm64-cu132",
                        "tag_last_pushed": "2026-03-01T00:00:00Z",
                    }
                ],
                "next": f"{path}?page=2",
            },
            {
                "results": [
                    {"name": "qwen4", "tag_last_pushed": "2026-02-01T00:00:00Z"},
                    {
                        "name": "qwen4-x86_64-cu130",
                        "tag_last_pushed": "2026-01-01T00:00:00Z",
                    },
                ],
                "next": None,
            },
        ]
        digest = f"sha256:{'b' * 64}"
        checks = app.PreflightChecks("vllm/vllm-openai:qwen4", Mock())
        with (
            patch.object(checks._tag_checker, "_read_registry_json", side_effect=pages) as read,
            patch.object(checks._tag_checker, "_docker_platform", return_value=("linux", "arm64")),
            patch.object(
                checks._tag_checker,
                "_registry_tag_platforms",
                return_value=(digest, {("linux", "arm64")}),
            ),
        ):
            warning = checks.check_newer_image_tags(include_digests=True)
        self.assertEqual(read.call_count, 2)
        self.assertIsNotNone(warning)
        self.assertIn(
            f"docker pull docker.io/vllm/vllm-openai:qwen4-arm64-cu132@{digest}",
            warning,
        )
        self.assertNotIn("qwen4-x86_64-cu130", warning)

    def test_ghcr_litellm_tags_are_checked_by_stable_semantic_version(self):
        image = (
            "ghcr.io/berriai/litellm:v1.108.28@sha256:"
            + "a" * 64
        )
        checks = app.PreflightChecks(image, Mock())
        digest = f"sha256:{'b' * 64}"
        read_registry = Mock(
            side_effect=[
                {"token": "temporary-token"},
                {
                    "tags": [
                        "v1.108.28",
                        "v1.109.2",
                        "v1.110.0",
                        "v1.111.0-rc.1",
                        "v2.0.0",
                    ]
                },
            ]
        )
        with (
            patch.object(checks._tag_checker, "_read_registry_json", read_registry),
            patch.object(checks._tag_checker, "_docker_platform", return_value=("linux", "amd64")),
            patch.object(
                checks._tag_checker,
                "_registry_tag_platforms",
                return_value=(digest, {("linux", "amd64")}),
            ) as inspect,
        ):
            warning = checks.check_newer_image_tags(include_digests=True)

        self.assertIsNotNone(warning)
        self.assertIn("Newer semantic versions", warning)
        self.assertIn("LATEST  v1.110.0", warning)
        self.assertIn("v1.109.2", warning)
        self.assertNotIn("v1.111.0-rc.1", warning)
        self.assertNotIn("v2.0.0", warning)
        self.assertIn(
            "docker pull ghcr.io/berriai/litellm:v1.110.0@" + digest,
            warning,
        )
        self.assertEqual(read_registry.call_count, 2)
        self.assertEqual(
            read_registry.call_args_list[1].kwargs["headers"]["Authorization"],
            "Bearer temporary-token",
        )
        self.assertEqual(inspect.call_count, 2)

    def test_caddy_semver_discovery_uses_newer_tags_in_the_same_major(self):
        checks = app.PreflightChecks(
            "caddy:2.11.9@sha256:" + "a" * 64, Mock()
        )
        baseline = datetime.fromisoformat("2026-01-01T00:00:00+00:00")
        newer = datetime.fromisoformat("2026-02-01T00:00:00+00:00")
        digest = f"sha256:{'b' * 64}"
        with (
            patch.object(
                checks._tag_checker,
                "_docker_hub_tags",
                return_value=[
                    ("2.11.9", baseline),
                    ("2.12.0", newer),
                    ("2.11.10", newer),
                    ("3.0.0", newer),
                ],
            ) as read_tags,
            patch.object(checks._tag_checker, "_docker_platform", return_value=("linux", "amd64")),
            patch.object(
                checks._tag_checker,
                "_registry_tag_platforms",
                return_value=(digest, {("linux", "amd64")}),
            ) as inspect,
        ):
            warning = checks.check_newer_image_tags(include_digests=True)

        self.assertIsNotNone(warning)
        self.assertIn("LATEST  2.12.0", warning)
        self.assertIn("2.11.10", warning)
        self.assertNotIn("3.0.0", warning)
        read_tags.assert_called_once_with("library/caddy")
        self.assertEqual(inspect.call_count, 2)

    def test_unresolved_tag_check_is_a_moderate_notice(self):
        checks = app.PreflightChecks("ghcr.io/berriai/litellm:v1.108.28", Mock())
        with patch.object(checks._tag_checker, "_ghcr_tags", side_effect=ValueError("unavailable")):
            warning = checks.check_newer_image_tags()
        self.assertIsNotNone(warning)
        self.assertTrue(warning.startswith("Image tag check:"))
        self.assertIn("unavailable", warning)
        self.assertIn("No newer-tag suggestions are available.", warning)
        self.assertNotIn("Image update check incomplete", warning)

    def test_invalid_ghcr_authorization_response_is_named_in_notice(self):
        checks = app.PreflightChecks("ghcr.io/berriai/litellm:v1.108.28", Mock())
        with patch.object(checks._tag_checker, "_read_registry_json", return_value=[]):
            warning = checks.check_newer_image_tags()
        self.assertIn("GHCR returned invalid authorization metadata", warning)

    def test_newer_tag_digest_failure_does_not_suggest_unpinned_pull(self):
        response = {
            "images": [
                {"tag": "26.02-py3", "pushedDate": "2026-02-01T00:00:00Z"},
                {"tag": "26.03-py3", "pushedDate": "2026-03-01T00:00:00Z"},
            ]
        }
        runner = Mock(
            return_value=subprocess.CompletedProcess([], 1, "", "registry unavailable")
        )
        checks = app.PreflightChecks("nvcr.io/nvidia/vllm:26.02-py3", runner)
        with (
            patch.object(checks._tag_checker, "_read_registry_json", return_value=response),
            patch.object(checks._tag_checker, "_docker_platform", return_value=("linux", "arm64")),
        ):
            warning = checks.check_newer_image_tags(include_digests=True)
        self.assertIsNotNone(warning)
        self.assertIn("Image tag check: Could not resolve tags", warning)
        self.assertIn("registry unavailable", warning)
        self.assertNotIn("docker pull nvcr.io/nvidia/vllm:26.03-py3", warning)

    def test_newer_tag_summary_checks_platform_without_commands(self):
        response = {
            "images": [
                {"tag": "26.02-py3", "pushedDate": "2026-02-01T00:00:00Z"},
                {"tag": "26.03-py3", "pushedDate": "2026-03-01T00:00:00Z"},
            ]
        }
        runner = Mock()
        checks = app.PreflightChecks("nvcr.io/nvidia/vllm:26.02-py3", runner)
        with (
            patch.object(checks._tag_checker, "_read_registry_json", return_value=response),
            patch.object(checks._tag_checker, "_docker_platform", return_value=("linux", "arm64")),
            patch.object(
                checks._tag_checker,
                "_registry_tag_platforms",
                return_value=("sha256:example", {("linux", "arm64")}),
            ),
        ):
            warning = checks.check_newer_image_tags()
        runner.assert_not_called()
        self.assertIsNotNone(warning)
        self.assertIn("LATEST  26.03-py3", warning)
        self.assertNotIn("Download command", warning)

    def test_newer_tags_only_suggest_matching_family_and_architecture(self):
        response = {
            "results": [
                {"name": "qwen4", "tag_last_pushed": "2026-01-01T00:00:00Z"},
                {
                    "name": "qwen4-arm64-cu132",
                    "tag_last_pushed": "2026-02-01T00:00:00Z",
                },
                {
                    "name": "qwen4-x86_64-cu132",
                    "tag_last_pushed": "2026-03-01T00:00:00Z",
                },
                {"name": "qwen4-nightly", "tag_last_pushed": "2026-04-01T00:00:00Z"},
                {"name": "cohere-asr-v2", "tag_last_pushed": "2026-05-01T00:00:00Z"},
            ],
            "next": None,
        }
        digest = f"sha256:{'a' * 64}"
        checks = app.PreflightChecks("vllm/vllm-openai:qwen4", Mock())

        def _platforms(reference):
            arch = "amd64" if "x86_64" in reference else "arm64"
            return digest, {("linux", arch)}

        with (
            patch.object(checks._tag_checker, "_read_registry_json", return_value=response),
            patch.object(checks._tag_checker, "_docker_platform", return_value=("linux", "arm64")),
            patch.object(
                checks._tag_checker, "_registry_tag_platforms", side_effect=_platforms
            ) as inspect,
        ):
            warning = checks.check_newer_image_tags(include_digests=True)
        self.assertIsNotNone(warning)
        self.assertIn("LATEST  qwen4-arm64-cu132", warning)
        self.assertNotIn("qwen4-x86_64-cu132", warning)
        self.assertNotIn("qwen4-nightly", warning)
        self.assertNotIn("cohere-asr-v2", warning)
        self.assertEqual(inspect.call_count, 2)

    def test_newer_tags_only_nightlies_produces_no_update(self):
        checks = app.PreflightChecks("nvcr.io/nvidia/vllm:26.02-py3", Mock())
        response = {
            "images": [
                {"tag": "26.02-py3", "pushedDate": "2026-01-01T00:00:00Z"},
                {"tag": "nightly-py3", "pushedDate": "2026-02-01T00:00:00Z"},
            ]
        }
        with patch.object(checks._tag_checker, "_read_registry_json", return_value=response):
            self.assertIsNone(checks.check_newer_image_tags(include_digests=True))

    def test_unknown_tag_family_produces_warning_not_suggestions(self):
        checks = app.PreflightChecks("vllm/vllm-openai:custom", Mock())
        response = {
            "results": [
                {"name": "custom", "tag_last_pushed": "2026-01-01T00:00:00Z"},
                {"name": "cohere-asr-v2", "tag_last_pushed": "2026-02-01T00:00:00Z"},
            ],
            "next": None,
        }
        with patch.object(checks._tag_checker, "_read_registry_json", return_value=response):
            warning = checks.check_newer_image_tags(include_digests=True)
        self.assertIsNotNone(warning)
        self.assertIn("cannot safely determine the tag family", warning)
        self.assertNotIn("docker pull", warning)

    def test_registry_platforms_cover_multi_and_single_platform_images(self):
        digest = f"sha256:{'a' * 64}"
        manifest_list = json.dumps(
            {
                "digest": digest,
                "manifests": [
                    {"platform": {"os": "linux", "architecture": "arm64"}},
                    {"platform": {"os": "linux", "architecture": "amd64"}},
                ],
            }
        )
        runner = Mock(
            side_effect=[
                subprocess.CompletedProcess([], 0, manifest_list, ""),
                subprocess.CompletedProcess([], 0, json.dumps({"digest": digest}), ""),
                subprocess.CompletedProcess(
                    [], 0, '{"os":"linux","architecture":"arm64"}', ""
                ),
            ]
        )
        checks = app.PreflightChecks("vllm/vllm-openai:qwen4", runner)
        self.assertEqual(
            checks._tag_checker._registry_tag_platforms("example:multi"),
            (digest, {("linux", "arm64"), ("linux", "amd64")}),
        )
        self.assertEqual(
            checks._tag_checker._registry_tag_platforms("example:arm"),
            (digest, {("linux", "arm64")}),
        )
        self.assertEqual(runner.call_args.args[0][-1], f"example:arm@{digest}")

    def test_unknown_platform_is_reported_instead_of_suggested(self):
        digest = f"sha256:{'a' * 64}"
        runner = Mock(
            side_effect=[
                subprocess.CompletedProcess([], 0, json.dumps({"digest": digest}), ""),
                subprocess.CompletedProcess([], 0, "{}", ""),
            ]
        )
        checks = app.PreflightChecks("nvcr.io/nvidia/vllm:26.02-py3", runner)
        with self.assertRaisesRegex(ValueError, "platform metadata unavailable"):
            checks._tag_checker._registry_tag_platforms("nvcr.io/nvidia/vllm:26.03-py3")

    def test_docker_server_architecture_is_normalized(self):
        runner = Mock(
            return_value=subprocess.CompletedProcess([], 0, "linux/aarch64\n", "")
        )
        checks = app.PreflightChecks("vllm/vllm-openai:qwen4", runner)
        self.assertEqual(checks._tag_checker._docker_platform(), ("linux", "arm64"))

    def test_tag_discovery_reports_missing_metadata_and_unsupported_registry(self):
        for image, response, expected in (
            (
                "nvcr.io/nvidia/vllm:missing",
                {"images": [{"tag": "current", "pushedDate": "2026-01-01T00:00:00Z"}]},
                "configured tag 'missing' was not found",
            ),
            (
                "nvcr.io/nvidia/vllm:current",
                {"images": [{"tag": "current", "pushedDate": None}]},
                "publication date is missing",
            ),
            ("other.example/vllm:current", {}, "tag discovery is not supported"),
        ):
            with self.subTest(image=image):
                checks = app.PreflightChecks(image, Mock())
                with patch.object(checks._tag_checker, "_read_registry_json", return_value=response):
                    warning = checks.check_newer_image_tags()
                self.assertIsNotNone(warning)
                self.assertIn(expected, warning)

    def test_tag_discovery_is_silent_when_no_later_tag_exists(self):
        checks = app.PreflightChecks("nvcr.io/nvidia/vllm:26.03-py3", Mock())
        with patch.object(
            checks._tag_checker,
            "_read_registry_json",
            return_value={
                "images": [
                    {"tag": "26.03-py3", "pushedDate": "2026-03-01T00:00:00Z"},
                    {"tag": "26.02-py3", "pushedDate": "2026-02-01T00:00:00Z"},
                ]
            },
        ):
            self.assertIsNone(checks.check_newer_image_tags())

    def test_docker_hub_rejects_external_pagination_link(self):
        checks = app.PreflightChecks("vllm/example:current", Mock())
        with patch.object(
            checks._tag_checker,
            "_read_registry_json",
            return_value={"results": [], "next": "https://other.example/tags"},
        ) as read:
            warning = checks.check_newer_image_tags()
        read.assert_called_once()
        self.assertIsNotNone(warning)
        self.assertIn("invalid Docker Hub pagination link", warning)


class TestSharedMemoryPreflight(unittest.TestCase):
    def setUp(self):
        self.runner = Mock(
            side_effect=[
                subprocess.CompletedProcess([], 0, "0, [N/A], [N/A]\n", ""),
                subprocess.CompletedProcess([], 0, "NVIDIA GB10\n", ""),
            ]
        )
        self.checks = app.PreflightChecks("unused-image", self.runner)
        self.output = io.StringIO()

    def test_shared_memory_threshold_and_model_labels(self):
        for dry_run in (False, True):
            for names in (["one"], ["one", "two"]):
                for available, success in ((524288, True), (524287, False)):
                    with self.subTest(
                        dry_run=dry_run, names=names, available=available
                    ):
                        self.setUp()
                        with (
                            patch(
                                "hls_preflight.Path.read_text",
                                return_value=(
                                    "MemTotal: 1048576 kB\n"
                                    f"MemAvailable: {available} kB\n"
                                ),
                            ),
                            redirect_stdout(self.output),
                        ):
                            if success:
                                self.checks.check_gpu_memory(
                                    names, 0.5, dry_run=dry_run
                                )
                            else:
                                with self.assertRaises(SystemExit) as error:
                                    self.checks.check_gpu_memory(
                                        names, 0.5, dry_run=dry_run
                                    )
                                self.assertEqual(error.exception.code, 1)
                        text = self.output.getvalue()
                        self.assertIn("Shared system memory", text)
                        self.assertIn("required: 512 MiB (0.50 GiB)", text)
                        self.assertIn("50% of 1024 MiB (1.00 GiB)", text)
                        self.assertIn("Available:", text)
                        self.assertIn(
                            "model 'one'" if len(names) == 1 else "2 selected models",
                            text,
                        )
                        self.assertEqual("(dry-run)" in text, dry_run)

    def test_invalid_shared_memory_fails_explicitly(self):
        for data in (
            "",
            "MemTotal: 1048576 kB\n",
            "MemTotal: 0 kB\nMemAvailable: 0 kB\n",
            "MemTotal: 100 kB\nMemAvailable: 101 kB\n",
            "MemTotal: 100 kB\nMemAvailable: -1 kB\n",
            "MemTotal: 100 MB\nMemAvailable: 50 kB\n",
            "MemTotal: invalid kB\nMemAvailable: 50 kB\n",
        ):
            with self.subTest(data=data):
                self.setUp()
                with (
                    patch("hls_preflight.Path.read_text", return_value=data),
                    redirect_stdout(self.output),
                    self.assertRaises(SystemExit),
                ):
                    self.checks.check_gpu_memory(["one"], 0.5)
                self.assertIn("ERROR:", self.output.getvalue())

    def test_unreadable_meminfo_fails_explicitly(self):
        with (
            patch("hls_preflight.Path.read_text", side_effect=OSError("unreadable")),
            redirect_stdout(self.output),
            self.assertRaises(SystemExit),
        ):
            self.checks.check_gpu_memory(["one"], 0.5)
        self.assertIn("unreadable", self.output.getvalue())

    def test_capacity_only_preview_does_not_claim_available_memory_passed(self):
        with (
            patch(
                "hls_preflight.Path.read_text",
                return_value="MemTotal: 1048576 kB\nMemAvailable: 1 kB\n",
            ),
            redirect_stdout(self.output),
        ):
            self.checks.check_gpu_memory(
                ["one", "two"], 0.8, dry_run=True, capacity_only=True
            )
        text = self.output.getvalue()
        self.assertIn("capacity check (dry-run)", text)
        self.assertIn("cannot be verified", text)
        self.assertNotIn("passed", text)

    def test_capacity_only_rejects_budget_exceeding_total(self):
        with (
            patch(
                "hls_preflight.Path.read_text",
                return_value="MemTotal: 1048576 kB\nMemAvailable: 1 kB\n",
            ),
            redirect_stdout(self.output),
            self.assertRaises(SystemExit),
        ):
            self.checks.check_gpu_memory(
                ["one", "two"], 1.01, dry_run=True, capacity_only=True
            )

    def test_other_gpu_or_failed_identity_query_cannot_use_fallback(self):
        for name, code in (("NVIDIA RTX 4090", 0), ("", 1)):
            with self.subTest(name=name, code=code):
                self.setUp()
                self.runner.side_effect = [
                    subprocess.CompletedProcess([], 0, "0, N/A, N/A\n", ""),
                    subprocess.CompletedProcess([], code, name, "query detail"),
                ]
                with (
                    patch("hls_preflight.Path.read_text") as read_memory,
                    redirect_stdout(self.output),
                    self.assertRaises(SystemExit),
                ):
                    self.checks.check_gpu_memory(["one"], 0.5)
                read_memory.assert_not_called()
                self.assertIn("requires NVIDIA GB10", self.output.getvalue())


if __name__ == "__main__":
    unittest.main()
