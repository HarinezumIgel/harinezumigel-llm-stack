# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [12/11/2026 Versin 167]

### Changed
- Mount the configured LiteLLM YAML directly in the proxy instead of generating
  a separate runtime copy. Configuration must include
  `hls_litellm_socket.socket_handler` in `litellm_settings.callbacks`; recreate
  LiteLLM after changing the file.
- Show Caddy and LiteLLM bind-mount paths and access modes at startup, including
  dry runs, and show Caddy's container name in status output.
- Describe unsafe directory ownership or permissions without referring to
  sockets when the shared directory check is used for Caddy.
- Split large launcher and setup functions and share container helpers; no
  behaviour change.
- Reject an infinite or NaN `litellm_settings.keep_alive` when loading the
  configuration, as `--check-config` already does.

### Fixed
- Correct the truncated error message for invalid GHCR authorization metadata
  and mention Caddy in the `--stop` usage error.

### Removed
- Remove unused helpers for host-run LiteLLM processes and TCP port checks.
- Remove the unused `hls_proxy_ingress.py` and the handling of its systemd user
  service. The launcher no longer needs a systemd user manager and does not
  detect or stop an ingress service started by an older version; stop it before
  upgrading.

### Security
- Reject root invocation of the launcher and `test_configured_models` before
  reading configuration or creating logs, with a message to run without sudo.
  Verify Caddy and LiteLLM bind mounts and container user settings when reusing
  existing containers.

## [12/19/2026 Version 2.0.0/190]

### Added
- Add containerized Caddy ingress with HTTPS by default, optional HTTP, a
  configurable bind address, and a blocked-by-default LiteLLM admin UI.
- Persist Caddy's internal CA outside the installation, verify and restore it
  across container recreation, and display the public certificate fingerprint.
  HTTPS clients must trust the public root certificate.
- Support independent Caddy and LiteLLM targets and include either service in
  model groups for lifecycle, status, and log operations.
- Check Caddy and LiteLLM images alongside model images during configuration
  checks, without automatically downloading images or model files.
- Add an architecture chart and document the request path, client certificate
  trust, firewall considerations, and container security settings.

### Changed
- Run LiteLLM in a container behind Caddy. Caddy uses host networking and
  connects to LiteLLM over a Unix socket; LiteLLM and vLLM use Docker network
  `none` and communicate over per-model Unix sockets instead of published ports.
- Validate socket ownership and permissions and compare Caddy and LiteLLM
  container configuration before reuse. Reuse errors now include
  component-specific recreation commands.
- Block vLLM container reuse when runtime settings differ or cannot be verified;
  report added, removed, and changed settings and highlight security differences.
  Display structured values while identifying API-key changes without exposing
  credentials.
  Existing containers without the runtime-settings record require recreation.
- Split launcher functionality into focused runtime modules and share
  container security checks.
- Preserve sockets, Caddy state, and the configured CA directory on
  reinstallation, alongside logs and configuration backups. Other configuration
  is initialized from the checkout examples.
- Update model testing to exercise the containerized proxy and selected
  backends; add a preview mode and explicit recreation option.
- Clean LiteLLM's Docker log only; legacy native `litellm_*.log` files are no
  longer removed by the launcher.

### Compatibility
- Version-1, unmarked, and TCP/native installations are not automatically
  migrated. Review the installation instructions and back up configuration
  before reinstalling.

## [12/11/2026 Versin 165]

### Added
- Install a `~/.local/bin/test_configured_models` symlink to the installed
  test script, alongside the launcher command. Document the script by name
  and use its command directly from any working directory.
- Show a license-review/acceptance reminder before image download commands in
  configuration checks, including missing images, digest updates, and newer tags.
- Explain the tag-family, publication-date, nightly, and applicable Docker
  platform filters when image checks find no newer matching tags.
- Add an interactive deployment setup wizard with private logs and an explicit
  Qwen4 remote-code prompt.
- Validate model-declared required settings before startup. The Qwen4 example
  blocks launch until `trust_remote_code: true` is explicitly configured, with
  an actionable warning to review the model-provided code first.
- Compare configured model settings with Docker's stored configuration when
  reusing a container. Show differences side by side with a model-specific
  recreation hint, confirm matching settings, and warn when comparison fails.
- Check configured image digests and suggest later platform-compatible tags
  for supported Docker Hub and NVIDIA NGC images without pulling them.
- Warn when models use Docker privileged mode or trust remote model code,
  including when inspecting reused containers.

### Changed
- Keep `setup.py` checkout-only. Run its configuration wizard with the installed
  virtualenv and an explicit `--install-root`; reconfiguration reads existing
  installed settings without copying the installer into the deployment.
- Reject mismatched installation roots and model roots resolving to `/` in setup.
- Show recovery commands when setup exits with an error.
- Prompt for the installation root before installation changes. Default to
  `/opt/hls_llm_stack` and require that final directory name; preserve the
  existing deletion guards and validate roots in `--configure-only` too.
  Save the selected root and venv paths in the installed environment.
  Existing `/opt/litellm` installations are not moved automatically, and command
  names remain unchanged.
- Replace `install.sh` and the separate setup script with one `setup.py` that
  installs the stack and runs the configuration wizard; `--configure-only`
  reruns the wizard on a current installation.
- Move concise setup steps to `INSTALL.md` and make `/opt/hls_llm_stack/config/` the
  explicit location for deployment-specific changes.
- Expand `INSTALL.md` with a quick-start path and detailed Qwen4 instructions
  using its `coder` alias. Document manual image/checkpoint downloads before
  starting, explicit digest-pinned Docker pull and Hugging Face commands,
  upstream download URLs, and license/access acceptance requirements.
- Refresh the landing page with `setup.py`, `--check-config`, installed
  `test_configured_models` commands, and Qwen4 examples. Separate
  checkout-based development tests from installed CLI use in the contributor guide.
- Read the installation root from `INSTALL_ROOT` in `config/env.example`.
  Reinstallation requires `DELETE`, backs up configuration, preserves
  `logs/`, `install_logs/`, and `old_configs/`, and always creates a new venv
  using the checkout's reviewed dependencies and configuration examples.
- Pin LiteLLM to the reviewed 1.108.28 LTS wheel with platform-specific
  SHA-256 hashes; retain Prisma 0.15.0 and PyYAML 6.0.3, which satisfy its
  declared dependency ranges.
- Set `load_format: auto` for every example model. The Qwen4 example disables
  privileged access and remote code by default; the supplied checkpoint
  requires a reviewed `trust_remote_code: true` opt-in.
- Use standard yellow for warnings by default and apply
  `HLS_WARNING_COLOR` consistently, including to previously hard-coded warnings.
- Remove permanently retired demo-video links from the README and landing page.
- Move screenshots to `assets/pics`; streamline
  the README and landing page with recent changes and command overviews.

### Fixed
- Warn about configured security-sensitive settings even when a reused container
  still has them disabled or startup requirements fail. Preserve risk-assessment
  messages and explain when recreation would enable the risky capabilities.
- Recommend recreation to disable security-sensitive settings retained by reused
  containers when configuration disables them, with a container-local data warning.
- Keep CLI parameter and model errors concise instead of appending usage or
  full help; explicit `--help` still shows the complete guide.
- Locate runtime configuration from the resolved installed launcher path before
  requiring `INSTALL_ROOT`. Reject a configured root that resolves elsewhere
  instead of switching installations; normal use needs no shell export.
- Document installed `test_configured_models` commands and separate
  checkout-based tests from installed runtime use. Clarify that `--check-config` reports missing
  images, while start/dry-run checks report missing model directories.
- Refuse container reuse when a required setting or configured security setting
  (`privileged` or `trust_remote_code`) differs from Docker's stored configuration
  or cannot be verified. Use a shared security-setting registry for warnings and
  critical reuse checks; leave already-running containers untouched.
- Forward configured `model_info.load_format` to vLLM as `--load-format` and
  compare it with reused container settings.
- Correct the RAG group examples, coder aliases, ports, and memory budgets in
  the README and landing page.
- Correct the example configuration's RAG GPU-budget comments.

## [12/07/2026 Revision 141]

### Added
- Add `run_tests.sh` to discover and run the complete unittest suite, with an
  optional `PYTHON` interpreter override.
- Add regression tests for symlink rejection and sequential model recreation.

### Changed
- Reduce example embedding and reranking GPU budgets to 0.03 (0.015 for the
  small mmarco reranker) so the `rag` group totals 0.77 instead of 0.87.
- Report models skipped after a startup failure or interruption as not loaded.
- Stop log cleanup when a symlink is encountered in a target path. Docker log
  inspection and truncation use the same no-follow file handle; even dry-run
  inspection now requires sudo.
- Allow `test_configured_models.py --recreate --preview` without confirmation.
- Update the example NVIDIA image to 26.11 and pin the Qwen4 image by digest.
  The Qwen4 example uses the `qwen4-35b-a3b-fp8` name and disables MTP.

### Fixed
- Accept the example's `orange` warning color without crashing on terminal output.
- Prevent image tag colons from coloring stopped model status rows as headings.
- Align Qwen4 and NVIDIA image tests with the example configuration.
- Keep installer log tests and their cleanup inside temporary directories.
- Isolate test configuration paths from the installed deployment and buffer
  expected error output from passing tests in the test runner.

## [12/04/2026 Revision 137]

### Added
- Add a Qwen4-35B-A3B FP8 example, including port 8019 and its API base.
  It uses the recipe's Qwen4 image, privileged Docker access, and trusted
  remote code, with an FP8 KV cache and one MTP draft token for DGX Spark.
  The actual context limit depends on the vLLM engine and hardware.
- Add per-model Docker image, privileged mode, Rust frontend, tensor
  parallelism, automatic model length, engine-ready timeout, and FlashInfer
  tuning options.
- Add standalone `--check-config` diagnostics for model settings, environment
  references, API URLs, groups, ports, and local availability of each model's
  effective Docker image (override or shared). Errors return a nonzero exit
  status; duplicate or unused model ports are warnings.
- Add regression tests for configuration checks, status warnings, model
  validation, and Qwen4 command construction.

### Changed
- Require configured vLLM Docker images to be present locally; report an
  explicit `docker pull` command when missing rather than downloading them.
  Driver probes and backend launches disable Docker's automatic image pull.
- Check the complete configuration and selected models' effective images in
  `test_configured_models.py` before changing services.
- Report already-empty Docker logs without truncating them again during cleanup.
- Show Docker privilege, Rust frontend, tensor parallelism and FlashInfer
  autotune settings in the vLLM startup summary; style the vLLM length label
  consistently with other summary labels.
- Label configured, launcher-default and unpassed vLLM options in startup
  summaries without claiming to know the engine's effective defaults.
- Validate known `model_info` fields using shared rules while allowing
  JSON-compatible custom LiteLLM metadata. Invalid values previously accepted
  through permissive conversions can now be rejected.
- Run configuration checks during `--status`, showing a red warning without
  stopping status output. Configuration-check summaries are green for a clean
  pass and red for errors or warnings on supported terminals.
- Recognize `vllm serve` when inspecting request logging in existing containers.

## [11/30/2026 Revision 134]

### Added
- Add container creation times in compact UTC format to `--status` and combine
  state and readiness in one column. Report invalid Docker timestamps as errors.
- Add regression coverage for timestamp formatting and invalid values.

### Changed
- Update the example RAG groups and README for Qwen2.5-14B inference,
  Qwen2.5-7B judging, and the `inference_old` Mistral alias. Remove the
  outdated `quick` group and update the documented GPU memory budgets.

## [11/18/2026 Revision 125]

### Added
- Add startup readiness to `--status` for running vLLM containers and the
  LiteLLM proxy, distinguishing ready, starting, and unknown based on logs from
  the current run. Warn when readiness logs cannot be identified; readiness
  indicates startup completion, not current API health.
- Add opt-in per-start vLLM request logging with `--request-logging`
  (`--enable-log-requests` alias) and an explicit disable option. Logging
  defaults off; existing containers need one `--start --recreate` (with
  `rebuild: true`) to gain per-start control. Warn that request logs may contain
  prompt content.
- Add installer guidance and regression coverage for request logging and
  status readiness.
- Add the project status image to the README and documentation landing page.

## [11/10/2026 Revision 114]

### Added
- Add Qwen2.5-7B-Instruct as the `qwen2.5-7b` example model, with its API
  endpoint settings and membership in the `rag` and `quick` groups.
- Add standalone, read-only `--status` output for all configured models and the
  LiteLLM proxy. Show matching container state, ID, image, uptime or exit
  status, and published ports, including models without containers; show
  LiteLLM process IDs and configured endpoint details. Report query errors
  explicitly, and clarify that process/container state does not indicate API
  readiness.
- Add regression tests for status output, configured-service scoping, terminal
  colors, standalone argument validation, and query failures.

## [10/29/2026 Revision 102]

### Added
- Mandatory install logs: every `install.sh` run writes its output and each
  `y/N` answer to `install_logs/install-YYYYmmdd-HHMMSS.log` in the checkout
  (directory mode 700, file mode 600, ignored by git). Each log records start
  time, user, host, repository commit, arguments, and the finish time with exit
  status, including Ctrl+C, SIGTERM, and hangup. Setup aborts if the log cannot
  be created.
- Exclude the final editor prompts and editor sessions from install logs, so
  configuration secrets viewed or typed there are not logged.
- Copy the finished install log to `/opt/litellm/install_logs/` when
  `/opt/litellm` exists and is owned by the installing user.
- Report the path of a replaced virtual environment backup
  (`/opt/litellm/venv_backup_*/venv`) after the configuration backups at the
  end of setup.
- Regression tests for install logging and the Prisma hash pin.

### Changed
- Reword the existing virtual environment prompts: the pinned LiteLLM version is
  installed either way; the choice is only between reusing the environment and
  creating a fresh one.
- Identify the launcher as 1.5.3/102 in output and startup audit records.
- Document install logs and list them with proxy startup audit records as
  project-specific audit evidence in the October incident document.

### Fixed
- The `nano` hints after copying `env` and `config.yaml` printed raw color escape
  codes instead of colored text.

### Security
- Hash-pin Prisma 0.15.0 (LiteLLM 1.106.2 requires `prisma>=0.11.0,<1.0`).
  The installer downloads the Prisma and PyYAML wheels with `--require-hashes`
  before installing, then installs those verified wheels with the hash-pinned
  LiteLLM wheel. Prisma's own dependencies are still resolved per host and are
  not hash-pinned.

## [29/10/2026 Revsion 96]

### Added
- Append the checked LiteLLM package version, launcher version, and UTC timestamp
  to proxy logs before background or streamed startup; abort if recording fails.
- Print the installed LiteLLM version at startup, including dry-runs, without
  importing LiteLLM; identify the launcher as 1.5.2/91 in output and audit records.

### Security
- Hash-pin PyYAML 6.0.3 for the proxy and launcher pip fallback using all
  published non-yanked wheels. Resolve other proxy dependencies per host
  rather than locking one host's complete environment. Keep apt/dnf PyYAML OS-managed.
- Pin the example NVIDIA vLLM image to its registry-verified multi-platform
  SHA-256 digest; document Docker's content verification and explicit pin updates.
- Block October's compromised LiteLLM 1.107.0 and `cook`/`sitecustomize`
  startup-hook indicators before installation, proxy startup, or batch reuse.
  Retain blocks for historical March releases 1.82.7/1.82.8 and `litellm_init.pth`.
  Inspect files without starting the affected environment's Python or pip.
- Install October's recommended fallback LiteLLM 1.106.2 using platform-specific
  wheel URLs and SHA-256 hashes, with cache bypass and forced reinstall. Dependency-check
  failures now abort setup.
- Document credential rotation, host investigation, and trusted rebuilds;
  upgrading the package alone does not remediate an affected host.
- Document October 21 PyPI and Docker exposure windows, including compromised
  official images; do not use March indicators as an October safety assessment.

## [10/28/2026 Revision 90]

### Added
- Configuration for BAAI BGE M3 embeddings and BGE reranker v2 M3 in `rag`,
  retaining Mistral, Guard, Judge, and LiteLLM.
- A `rag_old` group with Mistral, Guard, Judge, LiteLLM, Snowflake Arctic Embed L
  v2.0 (`snowflake-embedder`), and the multilingual mMARCO MiniLM cross-encoder
  (`mmarco-reranker`).
- Backend ports 8014-8017 and matching API-base environment variables for the
  four embedding/reranking models.
- LiteLLM API aliases `bge-m3-embedder`, `bge-reranker`, `snowflake-embedder`, and
  `mmark-xencoder` via `router_settings.model_group_alias`. Original API model
  names, backend served names, and CLI group members remain supported unchanged.
- CLI start examples for an embedding encoder (`snowflake-embedder`) and
  cross-encoder (`mmarco-reranker`) in `--help`, the README, and documentation
  landing page.
- Regression coverage for RAG group membership, provider/backend name agreement,
  ports, local directories, runtime settings, and combined memory budgets.

### Changed
- Renamed the legacy CLI aliases to `snowflake-embedder` and `mmarco-reranker`,
  including group references and help examples; API and backend names are unchanged.
- Kept encoder documentation focused on individual backend lifecycle commands
  rather than RAG-specific integration and HTTP request examples.
- Documented that API-alias changes require only a LiteLLM restart, not backend
  recreation. The RAG additions use configuration only; launcher/runtime code
  is unchanged.

### Fixed
- Exposed `snowflake-embedder` and `mmarco-reranker` as LiteLLM API aliases as
  well as CLI aliases, retaining `mmark-xencoder`.
- Added missing CLI aliases `bge-m3-embedder` and `bge-reranker` so the BGE
  models appear in `--list` and can be started using the same names as their API aliases.
- Pylance diagnostics in multi-model tests by typing fixtures, mock callbacks,
  configuration data, and subprocess handles, with explicit optional-value checks.

## [10/26/2026 Revision 81]

### Changed
- Grouped recreation stops all running containers for selected backends before
  checking the combined new memory budget. Dry-runs leave them running and
  explicitly distinguish total-capacity previews from post-stop availability.
- GB10 memory preflight uses shared system memory (`MemAvailable` / `MemTotal`)
  when NVIDIA GPU memory counters are unavailable, for both starts and dry runs.
- The installer now backs up legacy config files instead of copying them into
  active paths, initializes missing active configs from current examples, and
  reports exact backup paths. Fresh installs clearly report when no old config
  needed backing up.
- Omitted `model_info.generation_config` now explicitly selects `vllm`, rather
  than inheriting model generation defaults through vLLM's `auto` default.
  Set `auto` explicitly to retain the previous behavior; recreate backend
  containers to apply changed startup defaults.
- Sampling defaults in the example configuration and README Mistral sample now
  live in `model_info.override_generation_config`, not `litellm_params`.
  Qwen3.5 uses the selected repetition penalty of `1.0` and an integer `top_k: -1`.
- Duplicate parameters in `litellm_params` and
  `model_info.override_generation_config` are rejected during configuration
  loading. Summaries identify backend and proxy defaults explicitly.
- `--list` now prints compact alias and model-group tables only; invocation
  without arguments retains detailed model settings.
- `--help` no longer includes the model runtime-values dump; command examples
  and usage guidance remain.

### Added
- Shared terminal styling across lifecycle commands and batch startup, including
  readiness/failure summaries; raw backend log output is left unchanged.
- Theme-aware ANSI styling for help and alias/group listings, automatically
  disabled for redirected output, unset/dumb terminals, and `NO_COLOR`.
- Multiple positional model names/aliases and ordered `model_groups` selections
  through `--group`, including status, stop, and finite log operations.
- Sequential batch startup with full selection preflight, HTTP readiness checks,
  bounded live startup logs, automatic failure diagnostics, and final summaries.
- `--startup-timeout`, `--startup-logs` for single-model opt-in, and `--quiet`;
  batch streaming conflicts fail before launch.
- Regression coverage for readiness, failure, interruption, and follower cleanup.

### Changed
- Removed CLI overrides for backend ports and vLLM runtime settings. Configure
  ports in `litellm_params.api_base` and runtime settings in `model_info` in
  `config.yaml`; request-level sampling overrides remain supported.
- Removed the CLI auto-port range settings from the example environment.
- Group resolution and bounded startup monitoring live in focused sibling modules.
  Installation checks their presence; renamed and symlinked commands resolve them
  relative to the source script.

## [10/21/2026 Revision 66]

### Changed
- `README.md`: clarified that the launcher is not limited to NVIDIA DGX Spark and documented Unix host, Docker/NVIDIA GPU passthrough, architecture, GPU, and driver compatibility requirements for the selected NVIDIA vLLM image
- `harinezumigel-llm-stack.py`: help examples, startup banner, parser usage errors, and command hints now derive the executable name from the invoked script or symlink

### Added
- Regression tests for renamed script and symlink names across help output, parser errors, startup banner, and command hints

## [10/21/2026 Revision 67]

### Added
- `install.sh`: final red reminder asking whether `<INSTALL_DIR>/.env` has been updated to match the user's LLM setup
- `harinezumigel-llm-stack.py`: support for `model_info.compilation_config` and `model_info.structured_outputs_config`, forwarded as JSON through `--compilation-config` and `--structured-outputs-config`; both settings appear in model listings, dynamic help, and startup summaries
- `config.yaml.example` and `README.md`: nested examples for compilation mode and the `xgrammar` structured-output backend, with vLLM version-compatibility guidance in the README
- Regression coverage for JSON config forwarding, installation-directory startup validation, and LiteLLM log-directory creation and cleanup
- `harinezumigel-llm-stack.py`: startup NVIDIA compatibility probe before vLLM model launch (`--start` paths), using a lightweight `docker run --gpus all` check
- `harinezumigel-llm-stack.py`: mismatch parser for NVIDIA runtime error output to report required and detected driver versions when available

### Changed
- `harinezumigel-llm-stack.py`: LiteLLM configuration is always read from `INSTALLED_BASE / "config.yaml"`; `LITELLM_CONFIG` is no longer required or used as an environment override
- `harinezumigel-llm-stack.py`: installation paths use `INSTALLED_BASE` (`/opt/litellm`), with deployment settings in `/opt/litellm/config/env`
- `harinezumigel-llm-stack.py`: all operations abort at script startup if the installation directory is missing, before environment loading
- LiteLLM logs now use only `/opt/litellm/logs`; the directory is created when needed, except during dry runs and cleanup. Cleanup checks for the directory before removing `.log` files and leaves outside files untouched; symlinks are not followed
- `install.sh`: LiteLLM setup no longer force-pins `fastapi<0.115.0` and `sse-starlette<2.0.0`; it now relies on `litellm[proxy]` dependency resolution and validates with `pip check`
- `harinezumigel-llm-stack.py`: deprecated `model_info.enable_reasoning` / `model_info.enable_thinking` startup mapping was replaced with `model_info.reasoning_config` (`--reasoning-config`), and `model_info.attention_config` (`--attention-config`) was added
- `harinezumigel-llm-stack.py`: startup NVIDIA compatibility probe is warning-only (startup continues) instead of hard-fail
- `harinezumigel-llm-stack.py`: `--recreate` authorization now reads only top-level `rebuild` per `model_list` entry (no `model_info.rebuild` fallback)
- `harinezumigel-llm-stack.py`: when top-level `rebuild` is missing, recreate is blocked by default and prints an explicit message requiring `rebuild: true`
- `README.md` and `config.yaml.example`: documented strict top-level `rebuild: true` requirement for `--recreate`
- `harinezumigel-llm-stack.py`: `stop_litellm` process matching is now scoped to commands that include `--config <LITELLM_CONFIG>` (removed broad binary-only match)
- `harinezumigel-llm-stack.py`: `start_litellm` now enforces a single-instance policy per `LITELLM_CONFIG` and refuses startup when another process uses the same config path
- `README.md`: API authentication safety wording now clarifies that auth enforcement is controlled by LiteLLM `master_key` configuration

### Fixed
- `harinezumigel-llm-stack.py`: strip whitespace-separated inline comments from `.env` values before variable expansion, preserving quoted and embedded `#` characters; this prevents false host mismatch warnings and API URLs losing their configured backend ports and falling back to port 80
- `harinezumigel-llm-stack.py`: report invalid bind hosts, permission failures, and other bind errors explicitly instead of incorrectly reporting that the port is already in use
- `install.sh`: avoided circular MCP conflict guidance where recreating the venv could reproduce the same incompatibility introduced by forced dependency pinning
- `harinezumigel-llm-stack.py`: reduced startup warning noise in recent vLLM images by removing `VLLM_LOG_LEVEL` injection and unsetting image-level `VLLM_VERSION`, `VLLM_FLASH_ATTN_SRC_DIR`, and `VLLM_LOG_LEVEL` before launching the API server

### Removed
- `BOOTSTRAP_ENV_FILE` and the unused `litellm_log_file` configuration field
- Legacy `LITELLM_LOG_FILE` configuration and fallback log-file handling; existing log files outside `/opt/litellm/logs` are no longer read or cleaned

## [1.2.0] - 2026-08-05

### Added
- `install.sh`: ask user before creating `/opt/litellm` (previously only asked when directory already existed)
- `install.sh`: ask user before copying each example config file individually
- `install.sh`: back up existing `.env` and `config.yaml` to date-and-time-stamped `.bak` files before overwriting (e.g. `.env_20260805_143022.bak`)
- `install.sh`: after installing `litellm[proxy]`, pin `fastapi<0.115.0` and `sse-starlette<2.0.0` to fix two incompatibilities with newer package versions
- `harinezumigel-llm-stack.py`: added `--stream-log` as a shortcut for `--show-log --follow`
- `harinezumigel-llm-stack.py`: `model_info.ipc` now accepts `host`, `ipc=<mode>`, or `--ipc=<mode>` and passes the normalized Docker IPC flag to `docker run`

### Changed
- `install.sh`: `.bak` filenames now include the time (`_HHMMSS`) in addition to the date, preventing collisions when backing up multiple times on the same day
- `install.sh`: directory-exists prompt now states that config files will be backed up and overwritten (not preserved)

### Fixed
- `install.sh`: when pinning LiteLLM proxy dependencies, the script now detects `mcp` in the LiteLLM venv, explains the `sse-starlette` incompatibility (`mcp>=3` vs LiteLLM `<2`), and instructs manual venv removal plus rerunning `install.sh` (no automatic deletion)
- `harinezumigel-llm-stack.py`: `--stream-log` is now mutually exclusive with `--show-log` and `--follow` to prevent contradictory log flag combinations
- `harinezumigel-llm-stack.py`: `--recreate` is now rejected when `--stop` is given
- `harinezumigel-llm-stack.py`: `--recreate` is now rejected unless both `--start` and a model/alias are given (previously only checked for `--start`)
- `harinezumigel-llm-stack.py`: `--recreate` is now rejected for the `litellm` target regardless of other flags
- `harinezumigel-llm-stack.py`: `start_litellm` command now sets `PYTHONPATH` to litellm's proxy directory before invoking the binary, fixing `ModuleNotFoundError: No module named 'proxy_server'`
- `install.sh`: litellm proxy startup failure due to `ImportError: cannot import name 'get_flat_dependant'` — caused by `fastapi>=0.115` removing the symbol; fixed by pinning `fastapi<0.115.0`
- `install.sh`: `sse-starlette` version conflict with pinned starlette resolved by adding `sse-starlette<2.0.0` to the pin step
- `harinezumigel-llm-stack.py`: `--start --show-log` was dumping hundreds of lines of logs from previous container runs; fixed by using `docker logs --since <timestamp>` (captured just before start) instead of `--tail 200`
- `harinezumigel-llm-stack.py`: `--show-log` was printing "Resolved alias" twice — fixed by passing the already-resolved model name to `show_vllm_logs` instead of the raw user input
- `harinezumigel-llm-stack.py`: `--clean-log` now prints a red warning when the container is running, explaining that `docker logs` caches the old EOF offset and a `docker restart` is needed to see new entries

## [1.1.0] - 2026-07-07

### Added
- `model_info.license` and `model_info.upstream` fields in `config.yaml` for all models
- `ModelDeployment.license` and `ModelDeployment.upstream` dataclass fields
- `--list` output now shows `license` and `upstream` for each model
- `config_metadata` block in `config.yaml` with repository license and third-party model notice
- `config.yaml.example` expanded from 2 models to 8 configured models:
  - `llama_guard3_8b`, `llama_3_1_8b`, `mistral_7b`
  - `qwen2_5_32b_awq`, `Qwen3-Coder-Next-AWQ`, `qwen3.6-27b`
  - `deepseek-coder-6.7b-instruct`, `deepseek-v4-pro-70b`
- Full vLLM runtime parameters per model: `quantization`, `kv_cache_dtype`,
  `generation_config`, `attention_backend`, `enable_prefix_caching`,
  `enforce_eager`, `enable_auto_tool_choice`, `tool_call_parser`,
  `max_num_seqs`, `max_num_batched_tokens`, `gpu_memory_utilization`
- `top_k` added to `litellm_params` for applicable models
- `install.sh` now auto-creates the LiteLLM virtual environment (`/opt/litellm/venv`) with user consent
- `install.sh` detects an existing venv and offers upgrade instead of blind recreation
- `install.sh` offers to open both `.env` and `config.yaml` for editing at the end
- `install.sh` shows GPU name, driver version, and memory for each detected GPU
- `install.sh` verifies Docker daemon is running (not just installed)
- `install.sh` steps are numbered with clear section headers
- `README.md` dedicated **Model Licenses** section
- `SECURITY.md` with responsible-disclosure policy (replaces `SAFETY_ANALYSIS.md`)

### Changed
- `install.sh` is significantly more verbose: every check and action is narrated
- `install.sh` summary shows venv step only if it was skipped
- `install.sh` next-steps section uses bullet points and clearer wording

### Fixed
- `install.sh`: `rm -f` on symlink path now distinguishes between symlinks and regular files;
  removing a regular file requires explicit confirmation to avoid accidental data loss
- `install.sh`: `sed -i` on `.env` now uses a `.bak` backup, removed only on success,
  so an interrupted write cannot corrupt the file
- `harinezumigel-llm-stack.py`: removed dead `force=True` parameter from
  `_docker_remove_container` — passing it would have bypassed the stop-before-remove
  safety sequence
- `harinezumigel-llm-stack.py`: `clean_vllm_logs` now validates that the Docker-reported
  log path starts with `/var/lib/docker/` and ends with `.log` before running
  `sudo truncate`, preventing privilege escalation via unexpected log paths
- `config.yaml` `qwen3.6-27b` upstream URL corrected from the org page
  (`https://huggingface.co/Qwen`) to the specific model page
  (`https://huggingface.co/Qwen/Qwen3.6-27B`)

### Removed
- `SAFETY_ANALYSIS.md` replaced by `SECURITY.md`

## [1.0.0] - 2026-06-30

### Added
- Initial public release as **harinezumigel-llm-stack**
- Core functionality for managing LiteLLM and vLLM deployments
- Docker container lifecycle management (start/stop/recreate)
- Automatic and manual port allocation
- Configuration-driven deployments (.env and config.yaml)
- Dry-run mode for safe testing
- Log viewing and inspection (`--logs`, `--follow`, `--log-path`)
- Runtime parameter overrides (context length, GPU memory, max seqs)
- Container reuse to avoid unnecessary rebuilds
- Fuzzy model directory matching
- Self-PID protection in LiteLLM stop operation
- Explicit SIGTERM signal for graceful process shutdown
- Comprehensive documentation (README, CONTRIBUTING, SECURITY)
- Example configuration files (.env.example, config.yaml.example)

### Security
- API key redaction in command output
- Read-only access to model files (Docker volumes)
- Scoped container operations (only manages vllm-* containers)
- No file modification operations (read-only script)
- Explicit flags required for destructive operations

### Safety Features
- Dry-run mode for all destructive operations
- Container reuse as default behavior (no accidental recreation)
- Port conflict detection before starting containers
- Detailed information display before destructive operations
- Self-process protection when stopping LiteLLM
- Graceful shutdown signals (SIGTERM) instead of force-kill

### Documentation
- Comprehensive README.md with usage examples
- SECURITY.md with vulnerability reporting policy
- ARGS_SUGGESTIONS.md with CLI improvement proposals
- CONTRIBUTING.md for contributor guidelines
- Example configuration files with detailed comments
- Inline code documentation and docstrings

### Technical Details
- Python 3.10+ with type hints
- Dataclass-based configuration management
- Environment variable expansion (shell-style and LiteLLM-style)
- Docker container state inspection and management
- Process management with pattern-based PID detection
- Port availability checking (system and Docker)

---

## Version History

### [1.0.0] - Initial Release
First stable release with core functionality and comprehensive documentation.

---

## Upgrade Notes

### From Pre-1.0 to 1.0.0

If you were using a pre-release version:

1. **Environment file location**: Ensure deployment settings are at `/opt/litellm/config/env`
2. **Config.yaml structure**: Verify `model_info` section includes required fields:
   - `context_length`
   - `max_input_tokens`
   - `max_output_tokens`
   - `gpu_memory_utilization`
3. **Container naming**: Old containers may need manual cleanup if naming changed
4. **API keys**: Now properly redacted in output - verify `LOCAL_VLLM_API_KEY` is set

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

---

## Links

- [Repository](https://github.com/your-username/setupllm)
- [Issues](https://github.com/your-username/setupllm/issues)
- [Discussions](https://github.com/your-username/setupllm/discussions)
