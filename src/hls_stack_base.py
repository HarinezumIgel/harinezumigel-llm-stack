"""Shared typing base for the launcher's stack mixins."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import hls_stack_support as dependencies
    from hls_env import AppConfigData
    from hls_preflight import PreflightChecks
    from hls_caddy import CaddyContainer, CaddyIngressConfig
    from hls_stack_support import ModelDeployment, StartOptions


class StackBase:
    """Declares state set by StackConfiguration and methods shared across mixins."""

    if TYPE_CHECKING:
        config: AppConfigData
        preflight_checks: PreflightChecks
        models: dict[str, ModelDeployment]
        model_groups: dict[str, list[str]]
        litellm_keep_alive: float | None
        litellm_debug: bool
        litellm_detailed_debug: bool
        _startup_image_updates_checked: set[str]

        # Methods implemented by sibling mixins, declared for static checking only.
        def _build_vllm_command(
            self,
            model: ModelDeployment,
            model_dir: Path,
            port: int | None,
            runtime: dict[str, int | float | str | None],
        ) -> list[str]: ...

        def _compare_reused_model_settings(
            self, model: ModelDeployment, container_name: str
        ) -> None: ...

        def _clean_docker_logs(
            self,
            containers: list[str],
            *,
            dry_run: bool,
            require_path: bool = False,
            service: str | None = None,
        ) -> None: ...

        def _container_matches_model(self, name: str, model_name: str) -> bool: ...

        def _docker_container_log_path(self, name: str) -> str | None: ...

        def _docker_container_state(self, name: str) -> str | None: ...

        def _docker_list_container_names(
            self, *, all_containers: bool
        ) -> list[str]: ...

        def _docker_remove_container(
            self, name: str, *, dry_run: bool = False
        ) -> None: ...

        def _docker_start_container(
            self, name: str, *, dry_run: bool = False
        ) -> None: ...

        def _docker_stop_container(
            self, name: str, *, dry_run: bool = False
        ) -> None: ...

        def _find_all_vllm_containers(self, model_name: str) -> list[str]: ...

        def _find_model_dir(
            self, model: ModelDeployment, *, dry_run: bool = False
        ) -> Path: ...

        def _find_running_vllm_containers(self, model_name: str) -> list[str]: ...

        def _is_safe_docker_log_path(self, log_path: str) -> bool: ...

        def _litellm_logs_dir(self, *, create: bool = True) -> Path: ...

        def _load_litellm_runtime_settings_from_file(self) -> None: ...

        def _managed_litellm_container(self) -> tuple[str, str] | None: ...

        def _managed_caddy_container(self) -> tuple[str, str] | None: ...

        def _model_preflight_checks(
            self, model: ModelDeployment
        ) -> dependencies.PreflightChecks: ...

        def _plan_litellm_start(
            self, *, recreate: bool
        ) -> tuple[str, list[str], str, tuple[str, str] | None]: ...

        def _plan_caddy_start(
            self, *, recreate: bool
        ) -> tuple[CaddyIngressConfig, CaddyContainer, tuple[str, str] | None]: ...

        def _litellm_ingress_state(self) -> str | None: ...

        def _stop_litellm_ingress(self, *, dry_run: bool) -> None: ...

        def _print_container_reuse_notice(
            self, container_name: str, model_name: str, port: int | None
        ) -> None: ...

        def _resolve_model_name(self, user_input: str) -> str | None: ...

        def _start_litellm_for_batch(
            self, *, dry_run: bool, recreate: bool, timeout: float = 900
        ) -> None: ...

        def _validate_socket_container(
            self, model: ModelDeployment, name: str
        ) -> None: ...

        def _vllm_readiness(self, container: str) -> str: ...

        def _wait_for_stop(
            self, label: str, remaining: Callable[[], list[str]]
        ) -> None: ...

        def _warn_model_security_settings(
            self, model: ModelDeployment, container_name: str, *, reuse: bool
        ) -> None: ...

        def check_config(
            self,
            *,
            image_models: set[str] | None = None,
            include_image_details: bool = False,
        ) -> dependencies.ConfigCheck: ...

        def clean_all_logs(self, *, dry_run: bool = False) -> None: ...

        def clean_litellm_logs(self, *, dry_run: bool = False) -> None: ...

        def clean_caddy_logs(self, *, dry_run: bool = False) -> None: ...

        def clean_vllm_logs(self, target: str, *, dry_run: bool = False) -> None: ...

        def generate_help(self) -> str: ...

        def list_aliases_and_groups(self) -> None: ...

        def list_models(self) -> None: ...

        def load_models(self) -> None: ...

        def show_all_container_status(self) -> None: ...

        def show_all_log_paths(self) -> None: ...

        def show_container_logs(
            self,
            container_name: str,
            *,
            tail: str = "200",
            follow: bool = False,
            show_log_path: bool = False,
            since: str | None = None,
            redact_values: tuple[str, ...] = (),
            pretty_debug: bool = False,
            source: str | None = None,
        ) -> None: ...

        def show_container_status(self, model_name: str) -> None: ...

        def show_litellm_log_path(self) -> None: ...

        def show_caddy_log_path(self) -> None: ...

        def show_caddy_logs(
            self, *, tail: str, follow: bool, show_log_path: bool
        ) -> None: ...

        def show_litellm_logs(
            self, *, tail: str, follow: bool, show_log_path: bool
        ) -> None: ...

        def show_running_model_connections(
            self,
            model_names: list[str] | None = None,
            *,
            containers: list[dict[str, str]] | None = None,
            proxy: tuple[str, str] | None = None,
            model_display: dict[str, tuple[str, str]] | None = None,
        ) -> None: ...

        def show_status(
            self,
            model_names: list[str] | None = None,
            *,
            model_display: dict[str, tuple[str, str]] | None = None,
        ) -> None: ...

        def show_vllm_log_paths(self, target: str) -> None: ...

        def show_vllm_logs(
            self, target: str, *, tail: str, follow: bool, show_log_path: bool
        ) -> None: ...

        def start_litellm(
            self,
            *,
            dry_run: bool = False,
            follow_log: bool = False,
            recreate: bool = False,
            timeout: float = 900,
        ) -> None: ...

        def start_caddy(
            self,
            *,
            dry_run: bool = False,
            follow_log: bool = False,
            recreate: bool = False,
            timeout: float = 900,
        ) -> None: ...

        def start_vllm(self, model: ModelDeployment, options: StartOptions) -> None: ...

        def stop_all_vllm(self, *, dry_run: bool = False) -> None: ...

        def stop_litellm(self, *, dry_run: bool = False) -> None: ...

        def stop_caddy(self, *, dry_run: bool = False) -> None: ...

        def stop_vllm(self, model_name: str, *, dry_run: bool = False) -> None: ...
