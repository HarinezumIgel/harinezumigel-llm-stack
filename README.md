# harinezumigel-llm-stack

<p align="center">
  <img src="https://raw.githubusercontent.com/HarinezumIgel/RAG-LCC/main/docs/assets/AI_Igel.png" alt="Hedgehog mascot" width="160">
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Built with Bash](https://img.shields.io/badge/Built%20with-Bash-4EAA25?logo=gnubash&logoColor=white)](https://www.gnu.org/software/bash/)
[![Built with Docker](https://img.shields.io/badge/Built%20with-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Powered by NVIDIA](https://img.shields.io/badge/Powered%20by-NVIDIA-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Built with vLLM](https://img.shields.io/badge/Built%20with-vLLM-7C3AED)](https://github.com/vllm-project/vllm)
[![Built with LiteLLM](https://img.shields.io/badge/Built%20with-LiteLLM-FF6F61)](https://github.com/BerriAI/litellm)
[![Built with PyYAML](https://img.shields.io/badge/Built%20with-PyYAML-2C8EBB)](https://github.com/yaml/pyyaml)

Manage a host-based [LiteLLM](https://github.com/BerriAI/litellm) proxy and
[vLLM](https://github.com/vllm-project/vllm) Docker backends with one CLI.
Select models or groups, check configuration, monitor startup, and inspect logs.
Your host architecture, GPU, and driver must support the selected vLLM image.
Setup also installs [test_configured_models.py](#test_configured_modelspy)
for sequential API smoke tests through LiteLLM.

## Contents

- **Overview:** [Recent changes](#recent-changes) · [Quick commands](#quick-commands) ·
  [RAG example](#use-case-experiment-with-rag-encoders-and-rerankers) ·
  [Screenshots](#screenshots)
- **Set up:** [Architecture](#components-at-a-glance) ·
  [Install](INSTALL.md) ·
  [Configure](#configure-the-deployment)
- **Operate:** [Run and switch workloads](#run-and-switch-workloads) ·
  [CLI reference](#cli-reference) · [test_configured_models.py](#test_configured_modelspy) ·
  [Troubleshooting and safety](#troubleshooting-and-safety)
- **Project:** [Security incident](#litellm-october-2026-incident) ·
  [Development](#development-and-project-information) · [Credits](#credits) ·
  [Disclaimer](#disclaimer)

## Recent changes

Since the last GitHub update:

- **One-step installation:** `python3 setup.py` installs the stack and runs the
  interactive configuration wizard. It creates command symlinks for
  `harinezumigel-llm-stack` and `test_configured_models` in `~/.local/bin`.
  Reinstallation requires `DELETE`, backs up configuration, retains log/backup
  directories, and always creates a new venv.
- **Installation paths:** choose `INSTALL_ROOT` at setup's prompt (default
  `/opt/hls_llm_stack`); the final directory must be `hls_llm_stack`.
  The installed launcher loads its own `config/env` without a shell export
  and rejects a configured root that differs from its resolved location.
- **Configuration diagnostics:** `--check-config` validates configuration and
  environment references, checks local images, and reports image update
  information without starting services.
- **Qwen4 and vLLM options:** a Qwen4 FP8 example adds a per-model image and Rust
  frontend. Use its `coder` alias, and download
  both the Docker image and complete LLM checkpoint before starting.
  The supplied checkpoint requires a reviewed `trust_remote_code: true` opt-in;
  full-context memory fit is unverified.
- **Safer reuse:** startup compares configured container settings with Docker's
  stored settings and shows differences and a recreate command. Security
  warnings highlight privileged mode and trusted remote code.
- **Image checks:** images must already be present locally; registry and
  platform-aware tag checks suggest updates without pulling them. Pull guidance
  includes license-acceptance reminders; no-newer-tag messages explain filters.
- **`test_configured_models.py` and logs:** `test_configured_models --recreate --preview`
  previews sequential model tests; actual tests stop configured services.
  Log cleanup rejects symlink paths and requires sudo for Docker logs, even in dry-run.
- **Concise errors:** parameter, model, and configuration errors do not append
  usage or full help. Request the guide explicitly with `--help`.
- **Model loading:** `load_format` is now forwarded to vLLM when configured;
  example models use `load_format: auto`.

See the [changelog](CHANGELOG.md) for details.

## Quick commands

| Task | Command |
|---|---|
| List aliases and groups | `harinezumigel-llm-stack --list` |
| Check configuration and images | `harinezumigel-llm-stack --check-config` |
| Check all configured service status | `harinezumigel-llm-stack --status` |
| Preview, then start Qwen4 (`coder` alias) | `harinezumigel-llm-stack coder --start --dry-run`<br>`harinezumigel-llm-stack coder --start` |
| Preview Qwen4 recreation after config changes | `harinezumigel-llm-stack coder --start --recreate --dry-run` |
| Inspect or follow Qwen4 logs | `harinezumigel-llm-stack coder --show-log --tail 100`<br>`harinezumigel-llm-stack coder --stream-log` |
| Stop Qwen4 | `harinezumigel-llm-stack coder --stop` |
| Start the alternative RAG workload | `harinezumigel-llm-stack --group rag --start` |
| Preview model smoke tests | `test_configured_models --preview` |
| Preview model recreation and smoke tests | `test_configured_models --recreate --preview` |

`--check-config` and `--status` are standalone commands. Dry-runs still perform
Docker, GPU, and potentially network checks. Recreation requires `rebuild: true`
and deletes container-local data; mounted model files are retained. For details,
see the [CLI reference](#cli-reference) and [test_configured_models.py](#test_configured_modelspy).

**Before a start or start dry-run, download both the configured Docker image(s)
and the complete LLM checkpoint.** They are separate downloads; pulling an image
does not download the model weights. For Qwen4, use the `model_info.docker_image`
override and store the checkpoint in `$MODEL_ROOT/Qwen4-35B-A3B-FP8`.
Review and accept the applicable licenses and assess the checkpoint code before
enabling `trust_remote_code`. See the
[Qwen4 download and startup instructions](INSTALL.md#example-qwen4).

## Use case: experiment with RAG encoders and rerankers

A group is a named, ordered selection in `model_groups` in `config.yaml`.
`--group rag` applies the command to that group's models and LiteLLM.
The example defines two RAG groups: `rag` uses Qwen2.5-14B and BGE;
`rag_old` uses Mistral, Snowflake, and mMARCO. Both include Guard, Judge,
and LiteLLM. The `code_assistence` group selects Qwen4 (`coder`) and LiteLLM:

```yaml
model_groups:
  rag: [inference, guard, judge, bge-m3, bge-reranker-v2-m3, litellm]
  rag_old: [inference_old, guard, judge, mmarco-reranker, snowflake-embedder, litellm]
  code_assistence: [coder, litellm]
```

Download every selected model's checkpoint and effective Docker image first.
`--start` creates missing backend containers and reuses existing ones;
`--stop` stops the selected services but leaves their containers in place.
Starting a group does not stop other groups or unselected models. Stop the
previous workload first if both cannot fit in memory. Shared group members
refer to the same services, not separate instances.

```bash
# Preview, then start the BGE-based RAG group.
harinezumigel-llm-stack --group rag --start --dry-run
harinezumigel-llm-stack --group rag --start

# After stopping client traffic, switch to the alternative encoder/reranker.
harinezumigel-llm-stack --group rag --stop &&
  harinezumigel-llm-stack --group rag_old --start

# Stop the group, check recent logs, or follow one backend's logs.
harinezumigel-llm-stack --group rag_old --stop
harinezumigel-llm-stack --group rag_old --show-log --tail 50
harinezumigel-llm-stack snowflake-embedder --stream-log
```

The launcher manages services; the client application orchestrates the RAG
pipeline and decides when to call inference, Guard, Judge, embeddings, or reranking.

## Screenshots

### Starting the RAG group
![RAG group startup and memory check](assets/pics/start_group.png)

### Status of running models
![Model status](assets/pics/Status.png)

### Stopping the RAG group
![RAG group shutdown](assets/pics/Stop.png)

### Checking configuration
![Configuration check](assets/pics/Config_Check.png)

## Legal
>  **Important** Provided **as is**, without warranty. Read the [disclaimer](#disclaimer)
> before use and validate before production deployment.
> This project is not affiliated with LLMStack (llmstack.ai / Promptly).

## Security
> LiteLLM exposes an admin UI at `/ui`. Restrict access; API authentication
> alone may not protect it. See the [security guidance](SECURITY.md#litellm-admin-ui).
>
> Model-provided code and Docker privileged mode can increase host exposure.
> Both are disabled by default; review the [model security settings](SECURITY.md#model-remote-code-and-container-privileges)
> before enabling either.

## LiteLLM October 2026 Incident

The installer currently pins LiteLLM **1.108.28 LTS**, Prisma **0.15.0**, and
pip-installed PyYAML **6.0.3**. Their wheel artifacts are SHA-256 verified;
other proxy dependencies are resolved by pip rather than locked as a complete
dependency set. The **1.106.2** pin in the incident guidance records the initial
response, not the current installer pin. See [INSTALL.md](INSTALL.md) for
installation details.

For detailed discussion of the LiteLLM October 2026 compromise,
forensic indicators, audit records, and project-specific mitigations,
see:
- [Project-specific mitigations and incident response](security_incidents/litellm-oct-2026.md)


Related LiteLLM security resources:

- [Upstream advisory](https://docs.litellm.ai/blog/security-incident-oct-21-2026)
- [Upstream investigation](https://docs.litellm.ai/blog/security-incident-oct-21-2026-attack-chain)

## Components at a glance

```text
Client (Copilot, RAG app, ...)
               |
               | OpenAI-compatible HTTP API
               v
+---------------------------------------------------------+
| Target host: 192.168.100.50                             |
|                                                         |
| +-----------------------------------------------------+ |
| | LiteLLM proxy (host process, LAN port 4000)         | |
| +------------+----------------------------------------+ |
|              |                                          |
|              | Local backend API requests               |
|              v                                          |
| Docker host ports bound to 127.0.0.1                    |
|   8003 -> [vLLM: Guard]                                 |
|   8001 -> [vLLM: Mistral] (alternative inference)       |
|   8013 -> [vLLM: Qwen2.5-14B inference]                 |
|   8018 -> [vLLM: Qwen2.5-7B judge]                      |
|   8014 -> [vLLM: BGE M3 embeddings]                     |
|   8015 -> [vLLM: BGE reranker]                          |
|   8005 -> [vLLM: coder_old] (alternative workload)      |
|   8019 -> [vLLM: Qwen4 / coder] (alternative workload) |
|              |                                          |
|       NVIDIA GPU / shared memory                        |
|       Model files mounted from /opt/models              |
|                                                         |
| harinezumigel-llm-stack CLI                             |
|   reads config/env + config/config.yaml                 |
|   manages Docker backends and the host LiteLLM process  |
+---------------------------------------------------------+
```

The CLI manages services; LiteLLM routes API requests. The client orchestrates
any guard/inference/judge pipeline. Model files must be downloaded separately.
Review [Docker and UFW security](SECURITY.md#critical-security-note-on-docker--ufw).

## Installation

From the repository root, run as your normal user:

```bash
python3 setup.py
```

At the installation-root prompt, accept `/opt/hls_llm_stack` or enter an absolute
path ending in `hls_llm_stack`, at least two directories below `/`. The example's
`INSTALL_ROOT` provides the suggestion; setup saves your selection and venv
paths in the installed environment without editing the checkout's examples.
Invalid paths are rejected before installation changes and checked again before
deletion. `--configure-only` rejects invalid or mismatched installation roots.
It cannot relocate an installation.
`setup.py` stays in the checkout; only runtime scripts are copied into the
installation. To reconfigure, run from the repository root:

```bash
/opt/hls_llm_stack/venv/bin/python ./setup.py --configure-only \
  --install-root /opt/hls_llm_stack
```

Substitute your installation root in both places. The wizard suggests current
installed settings, not checkout defaults. Without `--install-root`,
`--configure-only` uses `INSTALL_ROOT` from the checkout's `config/env.example`.
Setup requires an explicitly entered LiteLLM bind IP.
Existing `/opt/litellm` installations are not moved or deleted automatically;
see [installation-root guidance](INSTALL.md#choose-the-installation-directory).

This installs the stack and guides you through configuration in one run, but
does not download Docker images/model checkpoints or start services.
The configured image(s) and complete LLM checkpoint must be downloaded manually
before starting. Setup reports image availability; `--check-config` reports
missing images with pull guidance. Start/dry-run checks report missing model
directories. Review and accept each publisher's license/access requirements.
See [INSTALL.md](INSTALL.md) for requirements, prompts, and reinstall safety.

Setup creates two symlinks under `~/.local/bin`:

- `harinezumigel-llm-stack` → `$INSTALL_ROOT/src/harinezumigel-llm-stack.py`
- `test_configured_models` → `$INSTALL_ROOT/src/test_configured_models.py`

Both use installed scripts, not the checkout. Symlink creation failures abort
installation; existing regular files require confirmation before
replacement. If `~/.local/bin` is not already on `PATH`, setup warns; add
`export PATH="$HOME/.local/bin:$PATH"` to your shell profile.

**Deployment configuration is in `$INSTALL_ROOT/config/`**; the checkout's
`config/` directory contains example files. Paths below use the default root;
substitute your chosen root if different.

## Configure the deployment

The installer initializes `/opt/hls_llm_stack/config/env` and
`/opt/hls_llm_stack/config/config.yaml` from the
[env.example](config/env.example) and
[config.yaml example](config/config.yaml.example), then runs the configuration
wizard. Review and edit the installed files as needed before starting anything;
the catalog includes alternative models, not a recommendation to run them all.
To rerun only the wizard on a current installation, see
[Configure the deployment](INSTALL.md#configure-the-deployment).

Use the installed command from any working directory. It resolves its symlink
to locate the installation, loads that installation's `config/env` into its
process environment, and requires `INSTALL_ROOT` to resolve to the same root.
Missing/empty or mismatched values are errors; it never switches installations.
No manual shell export is needed. Do not run the runtime launcher from the
checkout. See [configuration discovery](INSTALL.md#how-the-launcher-finds-configuration).

- **`config.yaml` defines the models:** their names, aliases, groups, and runtime
  settings. See the [config.yaml guide](#configyaml-guide-models-groups-and-runtime-settings).
- **`env` defines deployment values:** URLs, ports, secrets, host paths, and
  Docker settings. See the [env guide](#env-guide-urls-ports-secrets-and-host-settings).
  Model entries reference these environment variables rather than embedding secrets.

### env guide: URLs, ports, secrets, and host settings

Edit `/opt/hls_llm_stack/config/env`:

- Keep `INSTALL_ROOT` equal to the installation's location. It is not a way
  to redirect the launcher to another installation.
- Set `MODEL_ROOT` to an absolute directory that does not resolve to `/`.
  It must not contain `:`. Store model directories beneath it.
  Mount it at `/models` with `VLLM_MODEL_VOLUME` (example: `/opt/models:/models`).
  Set `VLLM_CACHE_VOLUME` to a persistent host cache.
- Check `LITELLM_BIN` and `LITELLM_VENV_ACTIVATE` point to your proxy environment.
- Choose a `VLLM_DOCKER_IMAGE` compatible with your host; check `nvidia-smi`
  and the image's requirements rather than assuming the example tag fits.
  It applies to all models unless `model_info.docker_image` overrides it.
  Pin it with `@sha256:...`, as in the example, so a moved tag cannot silently
  change the selected image. Docker verifies the manifest and layer digests;
  a separate checksum implementation is unnecessary. See
  [backend image verification](SECURITY.md#nvidia-backend-image-pinning).
- Replace **both** placeholder keys: `LITELLM_MASTER_KEY` authenticates clients
  to the proxy; `LOCAL_VLLM_API_KEY` authenticates proxy-to-backend requests.
- The example exposes LiteLLM on the target host's LAN IP and keeps vLLM
  backends private on loopback. Replace the example LAN IP with your host's IP.
  For host-local clients only, also set `LITELLM_BIND_HOST=127.0.0.1`.

**Example: Copilot connects over the LAN; LiteLLM and vLLM run on the same
target host (`192.168.100.50`).**

```dotenv
LITELLM_BIND_HOST=192.168.100.50
LITELLM_PORT=4000
VLLM_HOST=127.0.0.1
VLLM_BIND_HOST=127.0.0.1

MISTRAL_7B_PORT=8001
MISTRAL_7B_API_BASE=http://${VLLM_HOST}:${MISTRAL_7B_PORT}/v1
```

Configure Copilot's API base URL as `http://192.168.100.50:4000/v1` and use
your `LITELLM_MASTER_KEY` for authentication. The request path is:

```text
Copilot -> 192.168.100.50:4000 (LiteLLM) -> 127.0.0.1:8001 (Mistral)
                                      -> 127.0.0.1:8003 (Guard)
```

`LITELLM_BIND_HOST` is the supported setting; **`LITELLM_HOST` is not used**.
Binding LiteLLM to its LAN IP is sufficient for LAN clients; `0.0.0.0` is not
required. Allow only intended clients through the firewall, and restrict access
to LiteLLM's `/ui` admin route.

`VLLM_BIND_HOST` controls where Docker publishes backend ports; `VLLM_HOST`
is the address LiteLLM uses to reach them. Prefer `127.0.0.1` for both when
only the local proxy needs access. Both default to `127.0.0.1` in fresh setup
and can be changed through the checkout's `setup.py --configure-only` mode.
For direct access, use the same reachable
interface IP for both and restrict access with firewall rules. A loopback
address cannot reach a container bound only to a LAN IP. Avoid `0.0.0.0`
unless all IPv4 interfaces need access.

Changing `VLLM_BIND_HOST` requires recreating affected backend containers.
Changing `LITELLM_BIND_HOST`, `VLLM_HOST`, or the backend URLs requires restarting
LiteLLM. Existing containers retain their original bind until recreated.
If your backends already bind to `127.0.0.1` and only `VLLM_HOST` was wrong,
correct it and restart only LiteLLM; no backend recreation is needed:

```bash
harinezumigel-llm-stack litellm --stop &&
  harinezumigel-llm-stack litellm --start
```

Each backend needs a distinct port and matching `*_API_BASE`; see the
[environment example](config/env.example). The launcher expands env references
and supports whitespace-separated inline comments; quote values containing a
literal whitespace-separated `#`.

Every model needs an explicit `model_info.model_dir`, matching a directory
under `MODEL_ROOT`, for example:

```text
/opt/models/
├── mistral-7b-instruct-v0.3/
├── llama-guard3-8b/
├── Qwen2.5-14B-Instruct/
├── Qwen2.5-7B-Instruct/
├── Qwen3-Coder-Next-AWQ/
├── Qwen4-35B-A3B-FP8/
├── bge-m3/
├── bge-reranker-v2-m3/
├── snowflake-arctic-embed-l-v2.0/
└── mmarco-mMiniLMv2-L12-H384-v1/
```

Find the model's download source in its `model_info.upstream` entry in
`config/config.yaml`. Follow its repository URL or publisher guidance.
Review and accept the applicable license and any required gated-access agreement
before downloading or using the checkpoint; authenticate with `hf auth login`
if access requires it. Download complete weights, tokenizer, configuration, and
required model code. The installer does not accept licenses on your behalf.

If you choose a different root, update both `MODEL_ROOT` and
`VLLM_MODEL_VOLUME`. For Qwen4, with the Hugging Face `hf` CLI available:

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir /opt/models/Qwen4-35B-A3B-FP8
```

The launcher does not download models. Keep weights and other persistent data
on mounted host storage. The deployment base is the configured `INSTALL_ROOT`
(default `/opt/hls_llm_stack`); `LITELLM_CONFIG` is not used.

### config.yaml guide: models, groups, and runtime settings

Use `/opt/hls_llm_stack/config/config.yaml` to define model entries, reusable groups,
and proxy settings. The following sections explain these parts together.

#### YAML structure and proxy settings

| Setting | Supported value / effect |
|---|---|
| `model_list` | List of model entries, each with `model_name`, `litellm_params`, and `model_info` |
| `model_list[].rebuild` | Boolean permission for explicit container recreation; defaults to false |
| `model_groups` | Named, ordered lists of model names, CLI aliases, or LiteLLM targets; no nesting or `all` |
| `litellm_settings.keep_alive` | Positive number of seconds, exported as `AIOHTTP_KEEPALIVE_TIMEOUT` |
| `litellm_settings.debug` | Enable proxy debug output; defaults to false, with `set_verbose` as a fallback when `debug` is omitted |
| `litellm_settings.detailed_debug` | Enable detailed proxy debug output; defaults to false |
| `router_settings.model_group_alias` | Map API aliases to configured model names; separate from CLI aliases |
| `general_settings.master_key` | LiteLLM client authentication; use `os.environ/LITELLM_MASTER_KEY` |

`litellm_params` supplies the backend `model`, `api_base`, and `api_key`, plus
LiteLLM request settings such as `request_timeout` and `num_retries`. Other proxy
settings are interpreted by the installed LiteLLM version, not forwarded as
vLLM command-line options.

#### The Qwen4 entry

This example illustrates the supplied Qwen4 FP8 profile and its `coder`
CLI alias. It is separate from the `inference` model in the `rag` group.
This example is for reference: **do not replace the existing
`qwen4-35b-a3b-fp8` entry for this walkthrough**, and do not add a duplicate
model or a second `model_list` key. The other model entries remain as supplied.
Download the image and complete checkpoint first. Before enabling
`trust_remote_code`, review the checkpoint code and dependencies and assess
the risks; the declared requirement blocks startup while it remains false.

```yaml
model_list:
  - model_name: qwen4-35b-a3b-fp8
    litellm_params:
      litellm_provider: openai
      model: openai/qwen4-35b-a3b-fp8
      api_base: os.environ/QWEN4_35B_A3B_FP8_API_BASE
      api_key: os.environ/LOCAL_VLLM_API_KEY
      request_timeout: 600
      num_retries: 0
    rebuild: true
    model_info:
      mode: inference
      model_dir: Qwen4-35B-A3B-FP8
      load_format: auto
      docker_image: docker.io/vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
      privileged: false
      ipc: host
      use_rust_frontend: true
      tensor_parallel_size: 1
      max_model_len: 1048576
      disable_flashinfer_autotune: true
      context_length: 1048576
      max_input_tokens: 786432
      max_output_tokens: 262144
      gpu_memory_utilization: 0.75
      max_num_seqs: 1
      dtype: auto
      generation_config: auto
      trust_remote_code: false
      required_settings:
        trust_remote_code:
          value: true
      enable_prefix_caching: true
      kv_cache_dtype: fp8
      attention_config:
        indexer_kv_dtype: fp8
      enable_auto_tool_choice: true
      tool_call_parser: qwen4
      reasoning_parser: qwen4
      alias: coder
      description: "Qwen4 FP8 reasoning and coding assistant with tool calling."
      upstream: "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8"
```

These are hardware-dependent starting values, not universal sizing rules.
The supplied `rag` group budgets 0.35 for inference, 0.16 for Guard, 0.20 for
the judge, and 0.03 each for embeddings and reranking (0.77 total; the
small mmarco reranker uses 0.015).
`rag_old` totals 0.675 with Mistral at 0.27. The alternative `coder_old` uses
0.90, while Qwen4 `coder` uses 0.75. Fractions are GPU memory budgets, not
compute limits.
Weights, KV cache, context size, concurrency, and unified-memory behavior all
affect whether the models actually fit.

Keep proxy authentication configured at the YAML top level:

```yaml
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
```

**Names matter:** `model_info.alias` is a case-sensitive CLI shortcut and must
be unique. It does not rename an API model. With this entry, vLLM serves
`qwen4-35b-a3b-fp8`, LiteLLM routes `openai/qwen4-35b-a3b-fp8`, and API clients
request `"model": "qwen4-35b-a3b-fp8"` even when it was started as `coder`.

#### Define reusable groups

The supplied example defines the following `model_groups` alongside
`model_list`. If your installed configuration predates a group, add it to the
existing mapping before using it. `--configure-only` does not import groups
from the example:

```yaml
model_groups:
  rag:
    - inference
    - guard
    - judge
    - bge-m3
    - bge-reranker-v2-m3
    - litellm
  rag_old:
    - inference_old
    - guard
    - judge
    - mmarco-reranker
    - snowflake-embedder
    - litellm
  code_assistence:
    - coder
    - litellm
```

Members are configured model names, aliases, or LiteLLM targets. Nested groups
and `all` are not allowed. Selection is ordered, with duplicates removed in
first-seen order. Positional models and `--group` cannot be combined.
Putting LiteLLM last starts it after backend readiness; stop operations also
follow the declared order.

#### Additional configuration keys

The launcher validates these required `model_info` values:

| Field | Accepted value |
|---|---|
| `context_length`, `max_input_tokens`, `max_output_tokens` | Positive integers |
| `gpu_memory_utilization` | Number greater than 0 and at most 1 |
| `model_dir` | Nonempty directory name under `MODEL_ROOT`; required for startup |

`rebuild: true` belongs at the **model entry level**, not inside `model_info`,
and permits explicit recreation.

| Optional `model_info` fields | Purpose |
|---|---|
| `mode` | Launcher classification for startup summaries and log hints (`inference`, `embedding`, or `rerank`) |
| `alias`, `description`, `detail`, `license`, `upstream` | CLI naming and model metadata |
| `dtype`, `quantization`, `kv_cache_dtype` | Weight / cache precision; match the model and image |
| `load_format` | Model loading format, forwarded to vLLM as `--load-format`; example models use `auto` |
| `max_tokens` | Optional LiteLLM model token-limit metadata |
| `input_cost_per_token`, `output_cost_per_token` | LiteLLM cost metadata; finite nonnegative numbers, not vLLM options |
| `cache_creation_input_token_cost`, `cache_read_input_token_cost` | LiteLLM cache-cost metadata; finite nonnegative numbers |
| `max_num_seqs`, `max_num_batched_tokens` | Concurrency and batching |
| `docker_image` | Per-model Docker image override; also used for the driver preflight |
| `privileged` | Run this model's container with Docker `--privileged`; grants broad host access |
| `required_settings` | Startup requirements; currently supports `trust_remote_code: {value: true}` or `{value: false}`, with an optional `message` field |
| `use_rust_frontend` | Set `VLLM_USE_RUST_FRONTEND=1` and launch via `vllm serve` |
| `engine_ready_timeout_s` | Positive integer seconds for `VLLM_ENGINE_READY_TIMEOUT_S` in the model container; omitted to use the image's vLLM default |
| `tensor_parallel_size`, `max_model_len`, `disable_flashinfer_autotune` | vLLM parallelism, model length (`auto` or positive integer), and FlashInfer startup tuning |
| `ipc`, `enforce_eager`, `trust_remote_code`, `enable_prefix_caching`, `enable_chunked_prefill` | Docker IPC and vLLM execution settings; only enable remote code for trusted models |
| `generation_config` | Generation config source; defaults to `vllm`, avoiding inherited model defaults |
| `override_generation_config` | Backend generation defaults, forwarded as JSON to vLLM |
| `attention_backend`, `attention_config` | Attention implementation settings |
| `compilation_config`, `structured_outputs_config`, `speculative_config` | Version-dependent vLLM config objects or JSON strings |
| `enable_auto_tool_choice`, `tool_call_parser`, `reasoning_parser`, `reasoning_config` | Tool calling and reasoning parsing |

Config objects are serialized to JSON for vLLM. Check the selected image's
schema: the launcher does not validate every forwarded setting, and values
such as `compilation_config.mode: max-autotune` are not supported everywhere.
Known `model_info` fields are type-checked when loading the config: token
counts must be positive integers, costs finite nonnegative numbers, and boolean
options must be booleans, 0/1, or recognized boolean strings. Config objects must be
JSON-compatible mappings (or JSON object strings where supported). Additional
LiteLLM metadata is allowed if it is JSON-compatible.
The complete set of known fields and nullable values is defined in
[model validation](src/hls_model_validation.py). An extra metadata key does not
automatically become a supported vLLM flag.
A parser nested in `reasoning_config` is moved to `--reasoning-parser`;
conflicting parsers and legacy `enable_reasoning` / `enable_thinking` keys
there are rejected.
#### Configuration / container differences

Model starts and dry-runs warn in yellow by default when Docker privileged mode or
`trust_remote_code` is enabled in configuration or a reused container, independently
of `required_settings`. Warnings identify the source and retain the risk-assessment
message. If a configured setting is still disabled in the existing container,
a separate note explains that recreation with the current configuration will
enable it and introduce those risks. Conversely, if the container retains an
enabled setting that configuration disables, the launcher recommends recreation
to disable it, warning that container-local data will be lost.
Reused containers retain their original
settings, so the launcher compares each model's configured settings with
Docker's stored container configuration. It shows config and container values
side by side only for configured settings that differ, and warns about
differences or inspection failures. A green confirmation appears when all
comparable configured settings match. Metadata not stored in Docker is omitted.
Reuse is blocked if a model-declared required setting or a configured security
setting (`privileged` or `trust_remote_code`) differs or cannot be verified.
An already-running container
is not stopped automatically.
For differences, the launcher prints a model-specific `--start --recreate`
command and reminds you to enable `rebuild: true` when necessary.
Structured values are hidden unless they use common speculative-decoding fields,
to avoid displaying arbitrary data. Docker's stored configuration is compared;
the running process is not inspected.
`privileged` matches Docker's `--privileged` flag and grants broad host access;
it is separate from the user the container runs as.
Both options are disabled when omitted. Startup summaries highlight enabled
security settings and note that existing containers require recreation to apply
changed settings.

The Qwen4 example adapts the [DGX Spark FP8 vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=dgx_spark_gb10&variant=default)
and defines the CLI name `qwen4-35b-a3b-fp8` with alias `coder`.
Its checkpoint must be downloaded separately into
`$MODEL_ROOT/Qwen4-35B-A3B-FP8` (default `/opt/models/Qwen4-35B-A3B-FP8`).
The directory name is not a CLI model name. Review and accept the applicable
image/model license terms before downloading. Pull the image pinned in the
supplied `model_info.docker_image` override:

```bash
docker pull \
  docker.io/vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
```

Use the image reference from your installed configuration; pulling it does not
download the checkpoint. Privileged access and remote code default to disabled,
but Qwen4 requires `model_info.trust_remote_code: true`. Review the model code
and assess the risks before enabling it; recreate existing containers afterward.

The example uses FP8 weights/cache, one active sequence, and a 0.75 GPU memory
budget. Its explicit 1,048,576-token context cannot automatically shrink to fit.
Full-context fit on GB10 is unverified; stop other models and monitor memory.
NVFP4 KV cache is unsupported on GB10.

Like the other models, Qwen4 leaves `engine_ready_timeout_s` unset to use its
image's vLLM default. This is separate from the launcher's readiness monitor
(900 seconds by default) and `test_configured_models.py`'s startup timeout.
Recreate existing containers to remove the previous engine-ready override.

After downloading both the configured image and complete checkpoint and
reviewing/enabling the required remote-code setting, preview and start:

```bash
harinezumigel-llm-stack coder --start --dry-run
harinezumigel-llm-stack coder --start
```

The example config enables n-gram speculative decoding for LLMs without a
model-specific speculative setup, except Qwen4, where it is disabled. The
n-gram profile uses five draft tokens and prompt lookup lengths 2–4. Embedding
and reranking models do not use speculative decoding; MTP and DFlash profiles
are preserved. `model_info.speculative_config` is forwarded as JSON to
`--speculative-config`. Set it to `null` to disable forwarding.
After recreating a container, check the vLLM engine startup log for a non-`None`
`speculative_config`; support and performance depend on the selected vLLM image
and workload.

Set backend generation defaults in `model_info.override_generation_config`,
a YAML mapping forwarded as JSON to vLLM's `--override-generation-config`:

```yaml
model_info:
  generation_config: vllm
  override_generation_config:
    temperature: 0.7
    top_p: 0.9
    repetition_penalty: 1.03
```

These settings are **active defaults used by vLLM**. Set `generation_config`
under the model's `model_info` in `/opt/hls_llm_stack/config/config.yaml`, alongside
`override_generation_config`, as shown above. `auto` and `vllm` are literal
values defined by vLLM, not names of models or groups. The launcher passes
this setting as `--generation-config`; if omitted, the launcher explicitly
passes `vllm` (rather than using vLLM's own `auto` default).
It determines the starting point:

- `auto` (explicit opt-in): load the model's generation configuration, then replace
  the specified values with those in `override_generation_config`.
- `vllm` (the launcher default): skip the model's generation configuration and
  apply your overrides to vLLM's built-in defaults.

Use keys supported by your image's vLLM version; the launcher forwards them
without filtering. Apply changes with `--start --recreate` (`rebuild: true` required).

Put backend sampling defaults in `model_info.override_generation_config`.
Proxy-only defaults in `litellm_params` remain supported, but duplicating a
parameter across both locations is rejected. Summaries label these sources
`backend default` and `proxy default`, not per-request values.

Explicit request values override backend defaults when forwarded by LiteLLM;
server-wide limits, such as `max_new_tokens`, still apply.

## Run and switch workloads

After installing, downloading model files, and configuring the groups above:

```bash
harinezumigel-llm-stack --list                 # aliases and groups
harinezumigel-llm-stack --check-config        # configuration diagnostics
harinezumigel-llm-stack                        # detailed model settings
# Preview container creation without launching model backends.
harinezumigel-llm-stack --group rag --start --dry-run
# Create and start missing backend containers; reuse any existing ones.
harinezumigel-llm-stack --group rag --start
harinezumigel-llm-stack --group rag --ps
```

The image must already exist locally, including for dry-runs and recreation.
Missing images produce a manual pull command; startup never pulls automatically.
Registry checks can suggest newer images without verifying model or driver
compatibility. Startup summaries distinguish configured values, launcher
defaults, and options not passed to vLLM.

To replace containers after changing backend settings, preview and then recreate:

```bash
harinezumigel-llm-stack --group rag --start --recreate --dry-run
harinezumigel-llm-stack --group rag --start --recreate
```

Recreation requires `rebuild: true` on each selected vLLM entry and removes
container-local data; mounted model files remain on the host.

Before switching, stop client traffic. Stop the old group **successfully**
before starting the new one:

```bash
# RAG -> code assistance (also stops/restarts the shared proxy)
harinezumigel-llm-stack --group rag --stop &&
  harinezumigel-llm-stack --group code_assistence --start

# Code assistance -> RAG
harinezumigel-llm-stack --group code_assistence --stop &&
  harinezumigel-llm-stack --group rag --start
```

This intentionally includes `litellm` in both groups, so switching restarts the
proxy as well as changing GPU workloads. If you want the proxy to stay up,
omit it from both groups and manage it separately with `litellm --start/--stop`.
LiteLLM can list configured models whose backends are currently stopped;
requests to those backends will fail.

If you have other models running, stopping `rag` alone will not free their
memory. Inspect `all --ps`, or deliberately stop the whole configured stack:

```bash
harinezumigel-llm-stack all --stop --dry-run
harinezumigel-llm-stack all --stop
```

`all --stop` stops LiteLLM first, then configured vLLM models.

### Startup, reuse, and failures

- Grouped `--start --recreate` validates the entire selection first, then stops
  all running vLLM containers belonging to the selected models (including old
  port variants) before checking the combined new memory budget and starting
  replacements sequentially. Containers outside the selection are untouched.
  If the memory check fails, selected backends remain stopped. LiteLLM is
  restarted only if included in the selection.
- Batch startup validates the selection, starts backends sequentially, and waits
  for HTTP `/health` to return 200. Docker's `running` state alone is not
  readiness. Already healthy reused backends do not replay old logs.
- `--startup-timeout SECONDS` sets a per-backend deadline (default 900).
  `--quiet` suppresses routine startup logs, not progress or failure diagnostics.
- Request logging is off by default, including on recreation. Add
  `--request-logging` to `--start` to enable vLLM per-request logs, including
  resolved `SamplingParams` such as `temperature`, in the existing container
  logs. `--enable-log-requests` is an alias; `--disable-log-requests` explicitly
  selects the default. These options require a vLLM selection and do not affect
  LiteLLM. Request logs may include prompt content.
- Existing containers require a one-time `--start --recreate` to gain per-start
  logging control (requires `rebuild: true`). After that, stop and start the
  container with or without `--request-logging` to change the setting without
  another recreation. If it is already running with the opposite setting, the
  launcher refuses to start it rather than interrupting it. Use
  `MODEL --show-log` or `MODEL --stream-log` to view logs.
- Failure or timeout stops the sequence with an error, diagnostics, a startup
  summary and a nonzero exit. Earlier starts remain running; later targets are
  not started and are reported as not loaded. Ctrl+C stops monitoring/further
  starts and leaves backends running (exit 130).
- Grouped starts reuse a LiteLLM process matching the config path without
  reloading it. Grouped `--start --recreate` restarts LiteLLM in group order;
  this does not require a `rebuild` setting for the proxy.
  Standalone `litellm --start` instead refuses a matching existing instance;
  stop then start it to reload configuration. An occupied port is not proof
  of a reusable proxy.

❗ **Important: Dry-run is not offline**

- It avoids model launches/recreation and readiness waiting, but still inspects
  Docker/GPU state.
- For backends needing launch, it checks available memory (dedicated GPU VRAM
  or GB10 shared system memory) and runs a short-lived GPU/image compatibility
  container.
- The configured image must be available locally; neither the compatibility
  probe nor the backend launch pulls an image automatically.
- Confirmed driver-version mismatches abort startup and dry runs; other
  compatibility-probe errors are warnings.
- Available memory must cover the configured GPU 0 budget; insufficient or
  unreadable memory aborts startup and dry-run. On NVIDIA GB10, unavailable GPU
  counters fall back to shared system memory. These checks do not guarantee loading.
- During grouped recreation dry-runs, selected containers remain running.
  If any selected backend is running, the memory preview checks the new budget
  against total capacity only and warns that post-stop available memory cannot
  be verified. The real start checks availability after stopping selected
  backends; individual checks still run before each replacement launch.

## CLI reference

Use `harinezumigel-llm-stack --help` for the full command help. A model's full
name and its alias are interchangeable in CLI selections.
`--status` must be used alone, without model selections or any other arguments
(including `--help`).
The supplied encoder aliases are `bge-m3-embedder` and `snowflake-embedder`;
cross-encoder aliases are `bge-reranker` and `mmarco-reranker`. Each start
command below selects one backend, without requiring a group or starting LiteLLM.
All four names also work as LiteLLM API aliases after restarting the proxy to
reload its configuration. The older API alias `mmark-xencoder` remains supported.
Container lookup matches the model's full Docker-safe name followed by a numeric
port, so similarly prefixed model names are not included in its logs or stops.

| Task | Command |
|---|---|
| Start an embedding encoder by CLI alias (Snowflake) | `harinezumigel-llm-stack snowflake-embedder --start` |
| Start a cross-encoder by CLI alias (mMARCO) | `harinezumigel-llm-stack mmarco-reranker --start` |
| Start the BGE embedding encoder by CLI alias | `harinezumigel-llm-stack bge-m3-embedder --start` |
| Start the BGE cross-encoder by CLI alias | `harinezumigel-llm-stack bge-reranker --start` |
| Select several backends without a group | `harinezumigel-llm-stack inference guard judge --start` |
| Wait for one backend with bounded startup logs | `harinezumigel-llm-stack inference_old --start --startup-logs` |
| Enable per-request sampling logs | `harinezumigel-llm-stack inference_old --start --request-logging` |
| Use a different readiness deadline | `harinezumigel-llm-stack --group rag --start --startup-timeout 600` |
| Preview selected recreation | `harinezumigel-llm-stack --group rag --start --recreate --dry-run` |
| Check configuration without starting services | `harinezumigel-llm-stack --check-config` |
| Read-only status of all configured models and LiteLLM | `harinezumigel-llm-stack --status` |
| Container status for configured models | `harinezumigel-llm-stack all --ps` |
| Recent grouped log snapshots | `harinezumigel-llm-stack --group rag --show-log --tail 50` |
| Follow one backend | `harinezumigel-llm-stack inference_old --stream-log` |
| Follow proxy logs | `harinezumigel-llm-stack litellm --show-log --follow` |
| Locate Docker and proxy logs | `harinezumigel-llm-stack all --show-log-path` |
| Clean proxy log files | `harinezumigel-llm-stack litellm --clean-log` |

### Configuration and status

Use `--status` alone to list configured models, Docker container details,
startup readiness, and LiteLLM process status. Unrelated containers are excluded.

Use `--check-config` alone to check the YAML, known model fields, environment
references, API URLs, groups, backend ports, and locally available effective
Docker images without starting services. Each model uses its image override or
`VLLM_DOCKER_IMAGE`; the shared variable must still be defined. Missing images
are errors with a manual pull command. Registry digest differences or failed
checks are warnings. Supported NGC and Docker Hub tag families also report
later platform-compatible tags, but not model or GPU compatibility. Registry
checks require network access and Docker Buildx; they do not pull images.
Before each set of `docker pull` suggestions, the check reminds you to review
and accept the image publisher's license terms and any required access agreement.
It does not accept licenses or prompt for acceptance.
When no newer matching tags are found, the note lists the filters applied:
tag-family pattern, publication after the configured tag, and exclusion of
nightly tags. Docker OS/architecture is listed only when newer family-matching
tags were inspected for platform support. These filters do not verify model
or NVIDIA driver compatibility.

`--status` runs the configuration check and continues even if it reports issues.
Readiness is inferred from startup logs, not current API health; inaccessible
or unidentifiable logs result in `unknown`. vLLM recognizes both Uvicorn and
Rust frontend startup-complete messages, including ANSI-colored logs.

| Check | `--check-config` | `--start` | `--start --recreate` | `test_configured_models` |
|---|---|---|---|---|
| Configuration | All models | All models | All models | All models |
| Effective image exists | Each distinct image | Selected image if launching | Selected image | Selected images |
| Registry digest and newer tags | Warnings only | If launching; warnings only | Warnings only | Selected images; warnings only |
| Local model files | No | Directory exists | Directory exists | Basic checkpoint-file checks |
| GPU memory and driver | No | When launching | Yes | When launching |
| Backend HTTP `/health` | No | Monitored starts | Monitored starts | Yes |
| Inference / embedding / reranking response | No | No | No | Yes, through LiteLLM |

Monitored starts include groups and multi-model selections. For one model, add
`--startup-logs`, `--quiet`, or `--startup-timeout SECONDS` to enable monitoring.
The test-script column describes actual tests; `--preview` checks configuration,
images, and local files without starting services or making API requests.

### Logs

`--stream-log` is shorthand for `--show-log --follow`; do not combine them.
Single-model starts without log streaming print a reminder to add `--stream-log`,
plus a command to follow the running model's logs. After group/batch startup,
the launcher prints separate `<target> --stream-log` commands, including
`litellm --stream-log` when LiteLLM is selected (even if already running).
Streaming a whole group indefinitely is not supported. Dry-runs do not print
these reminders.
Startup summaries and these log-following hints are grouped by `model_info.mode`:
`inference`, `embedding`, and `rerank`, with LiteLLM under Proxy. Missing mode and
`chat` display as Inference; other explicit modes retain their own category.
Categories and targets within each category use first-selection order. This only
changes display, not startup order, backend task detection, or other command output.
Category headings use the configured accent color (`HLS_ACCENT_COLOR`, cyan by
default), respecting non-interactive output and `NO_COLOR`.
Batch selections reject indefinite following; follow one target separately
after startup. `all --show-log` shows log paths rather than merged streams.
JSON-escaped stack traces are expanded for readability.
Startup monitoring filters logs by the current start timestamp for new,
recreated, or restarted containers, so previous runs' shutdown messages are not
replayed. Already-running containers retain recent log history in the startup
display. Standalone backend `--stream-log` (or `--show-log --follow`) shows only
the latest container run, using Docker's `StartedAt` timestamp, then follows new
output. `--show-log` without following shows the complete saved history by
default; use `--tail N` to limit it. Logs are not deleted by either operation.

Proxy logs are timestamped under `/opt/hls_llm_stack/logs`; this directory is created
when needed, except during dry runs or cleanup. Proxy cleanup removes only
`.log` files inside that directory, without following symlinks. Backend/all
`--clean-log` can truncate Docker logs: inspect paths and preview with
`--dry-run` before deleting diagnostics.

### Clean logs

Use `--clean-log` with a model name or alias, a group, `litellm`, or `all`:

```bash
# Preview cleanup for the selected group without changing any files.
harinezumigel-llm-stack --group rag --clean-log --dry-run

# Clean only the selected group's logs.
harinezumigel-llm-stack --group rag --clean-log

# Other selections:
harinezumigel-llm-stack guard --clean-log
harinezumigel-llm-stack litellm --clean-log
harinezumigel-llm-stack all --clean-log
```

- **vLLM backends:** truncate the managed Docker log files; containers are not
  stopped, removed, or recreated. Docker retains the files, so they are listed
  again on later runs; empty logs are reported as `Already empty`. Checking
  and truncating them requires sudo, including for a dry run. Cleanup
  stops on symlinks in the log path or its parent directories.
- **LiteLLM:** remove managed `.log` files under `/opt/hls_llm_stack/logs`, without
  following symlinks; cleanup stops if it encounters a symlink in a log path or
  parent directory. If the
  directory exists but contains no managed log files,
  cleanup reports `Status: ✓ Cleaned`. A missing directory is left absent and
  reported as skipped.
- **Groups:** clean only the selected members' logs. Proxy logs are included
  only if `litellm` is a member of the group.
- **`all`:** clean configured vLLM backend logs and LiteLLM proxy logs.

Cleanup deletes diagnostic history, not model weights or configuration. Services
are not restarted; running backends can immediately write new log entries.
Preview with `--dry-run` and save any logs you need before cleaning.

### Call the proxy

With the `rag` group running, replace the example host IP and placeholder key
with your own:

```bash
curl http://192.168.100.50:4000/v1/chat/completions \
  -H 'Authorization: Bearer YOUR_LITELLM_MASTER_KEY' \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2_5_14b_instruct","messages":[{"role":"user","content":"Explain retrieval-augmented generation briefly."}],"max_tokens":128}'
```

This calls the Qwen2.5-14B inference model directly through the proxy, not the
complete RAG workflow.

## test_configured_models.py

Use `test_configured_models` to check configured models end to end through
LiteLLM: chat completions, embeddings, or reranking, depending on the model.
Setup installs it in `~/.local/bin`, linked to
`$INSTALL_ROOT/src/test_configured_models.py`. Run the installed command from
any directory, not the checkout copy.
Its startup banner shows the invoked script name and the shared stack version.

Start with a preview:

```bash
test_configured_models --preview
```

Preview validates configuration, checks selected images and basic checkpoint
files, and lists planned tests without changing services or making API requests.
Configuration or image errors abort; missing model files are reported as SKIP.
Nothing is downloaded automatically.

**Actual tests stop LiteLLM and all configured model backends**, even when only
some models are selected. With `LITELLM_MASTER_KEY` configured, the script starts
the proxy, starts and tests each eligible model sequentially, then stops the
services. Stop client traffic before running:

```bash
# Test all configured models with available checkpoint files.
test_configured_models

# Test selected models by configured name or alias.
test_configured_models --models guard bge-m3-embedder

# Preview recreation, then recreate and test after confirmation.
test_configured_models --recreate --preview
test_configured_models --recreate
```

| Option | Purpose |
|---|---|
| `--preview` | Show the plan without service changes; also works with `--recreate` |
| `--models NAME_OR_ALIAS ...` | Select models; defaults to all configured models |
| `--recreate` | Rebuild selected containers; requires confirmation and top-level `rebuild: true` |
| `--startup-timeout SECONDS` | Startup deadline; default 1800 seconds |
| `--max-tokens COUNT` | Maximum generated tokens; default 1024, capped by each model's output limit |

Recreation deletes container-local data, not mounted model files.
Results are reported as PASS, FAIL, or SKIP. Failed tests continue after cleanup;
if a backend cannot be stopped, testing aborts to avoid overlapping models.
These options belong to `test_configured_models`, not the launcher.

## Troubleshooting and safety

Parameter, model, and configuration errors report the problem without appending
usage or full help. Use `harinezumigel-llm-stack --help` when you want the guide.

| Symptom | Check / action |
|---|---|
| CLI fails before showing help | Ensure `/opt/hls_llm_stack`, `config/env`, and required env settings exist; use the installer. |
| Setup error persists | See [setup recovery](INSTALL.md#configure-the-deployment). |
| Command or imports not found | Check `~/.local/bin` is on `PATH` and both command symlinks point to their installed scripts under `$INSTALL_ROOT/src`, with the `hls_*.py` helpers alongside them. |
| `INSTALL_ROOT` missing or does not match the located installation | Check `config/env` under the installed launcher's root. Set `INSTALL_ROOT` there to that root; do not point the command at the checkout or another installation. |
| Unknown CLI model | Use the exact `model_name` or `model_info.alias`, shown by `--list` (Qwen4: `qwen4-35b-a3b-fp8` or `coder`). The `model_dir` directory name is not a CLI name; this error is separate from missing downloads. |
| Model directory missing | Download the complete checkpoint from `model_info.upstream` into the subdirectory named by `model_info.model_dir` under `MODEL_ROOT`; verify the `/models` mount. Pulling the Docker image does not download model files. |
| Docker image missing | Use `--check-config` and pull the exact configured shared image or per-model override after reviewing and accepting its license/access terms. No image is downloaded automatically. |
| Backend/proxy port occupied | Inspect `ss -ltn` and container/process status. Fix conflicting ports/URLs; do not assume another service is reusable. |
| Driver compatibility failure | Compare `nvidia-smi` with `VLLM_DOCKER_IMAGE` requirements. Choose a compatible image or upgrade the driver, then explicitly recreate affected containers. |
| Insufficient VRAM / OOM | Stop the other workload first. Reduce context, concurrency, or memory budget only as appropriate; too small a budget cannot hold the weights/cache. Recreate to apply changes. |
| Request authentication failure | Use `LITELLM_MASTER_KEY` for clients; verify `litellm_params.api_key` references `LOCAL_VLLM_API_KEY` for backends. Recreate/restart affected services after key changes. |
| API model not found / invalid model | Use YAML `model_name` or a configured `router_settings.model_group_alias`, not a CLI-only alias. For BGE embeddings use `bge-m3-embedder` (or `bge-m3`), not `BAAI/bge-m3`. Keep `litellm_params.model` consistent with the backend's served name. |
| Configuration changes ignored | Stop/start only LiteLLM for proxy routing or API-alias changes. Recreate affected vLLM containers only when their startup settings change. |
| Proxy venv has dependency conflicts | Run `/opt/hls_llm_stack/venv/bin/pip check`; if reinstallation is needed, follow the stop/backup/`DELETE` flow in [INSTALL.md](INSTALL.md#reinstall-or-update). Setup always creates a new venv. |

For startup failures, inspect the relevant model's `--show-log --tail 100`
and preview `--start --recreate --dry-run` before changing the deployment.

- Container reuse is the default. There is no standalone container-removal
  option; removal happens implicitly during `--start --recreate`, which
  requires `rebuild: true` on each selected vLLM model. `--stop` leaves
  containers in place. Unselected models are not recreated.
  Container-local data is lost on recreation.
- Single-model, group, and `all` stop commands verify that selected backend
  containers are no longer running. LiteLLM stops wait for the matching proxy
  processes to exit after SIGTERM. Verification waits up to 10 seconds after
  the stop command/signal and exits with an error if anything selected remains
  running or its state cannot be queried. Dry-runs do not stop or wait.
- Model lifecycle operations target configured `vllm-` containers; LiteLLM
  process operations match its configuration path. Review selections before
  broad operations such as `all --stop` or log cleanup.
- Authentication is LiteLLM-controlled, not independently enforced by this
  launcher. Use strong keys, restrict config/backup permissions, firewall
  backend ports, and restrict the proxy and `/ui` appropriately.
- Keep debug logging off for sensitive workloads; do not publish raw logs,
  credentials, or request data. See [SECURITY.md](SECURITY.md) for scope and
  vulnerability reporting.

### Terminal output

Headings use bold, commands/aliases/groups use accent colors, and readiness,
warnings, and failures use status colors. No background colors are set; raw
backend logs are unchanged. Styling is disabled for redirected output,
unset/`dumb` `TERM`, or any `NO_COLOR` value (even empty).
Errors on stderr use the failure color based on stderr's terminal capability,
even when stdout is redirected. Setup displays configured-versus-required model
values in brown.

Set `HLS_SUCCESS_COLOR`, `HLS_FAILURE_COLOR`, `HLS_WARNING_COLOR`,
`HLS_ACCENT_COLOR`, and `HLS_HEADING_COLOR` in the deployment env. When unset,
the launcher uses `green`, `red`, `yellow`, `cyan`, and `default`; the example
environment sets the heading color to `magenta`. Accepted colors are the eight
standard terminal names, their `bright-` variants, `orange` (256-color palette),
and `default`. For low-contrast palettes, use `NO_COLOR=1`.

## Development and project information

The launcher entry point and lifecycle logic live in
`src/harinezumigel-llm-stack.py`; `hls_selection.py`, `hls_startup.py`,
`hls_preflight.py`, and `hls_terminal.py` separate selection, monitoring,
GPU/image checks, and terminal presentation.

From your existing checkout root:

```bash
python3 -m venv .venv
.venv/bin/pip install pyyaml pytest
PYTHON=.venv/bin/python ./run_tests.sh
```

Tests mock Docker/GPU operations; startup tests also use local subprocesses to
verify readiness and log-follower cleanup. Their bootstrap uses
`config/env.example`, without requiring an installed deployment. The runner
discovers all `test_*.py` files in `tests/`, returns a nonzero status on failure,
and accepts unittest discovery options such as `-v` or `-k NAME`. Without
`PYTHON`, it uses `python3`. Expected output from passing tests is buffered;
output from failed tests is shown with the failure. Configuration tests use
temporary fixtures or the checked-in examples, not the installed configuration.
Standard library discovery and pytest also work:
`.venv/bin/python -m unittest discover -s tests` or
`.venv/bin/python -m pytest tests/ -q`.
The development `.venv` is separate from the proxy's `/opt/hls_llm_stack/venv`.

Run automated tests from the checkout; use an installed deployment for manual
CLI checks. To install updated runtime code, follow
[Reinstall or update](INSTALL.md#reinstall-or-update). Private, ignored local
helpers are not distributed or required for installation.

See [CONTRIBUTING.md](CONTRIBUTING.md) for contributions,
[CHANGELOG.md](CHANGELOG.md) for changes, and
[GitHub issues](https://github.com/Harinezumigel/harinezumigel-llm-stack/issues)
for problems or questions.

### License and upstream projects

This repository is [MIT licensed](LICENSE). Referenced model weights have
their **own upstream licenses, access conditions, and usage restrictions**;
the repository license does not grant rights to those weights.
Container images also have their own publisher terms. Review and accept the
applicable licenses/access agreements before downloading or using images and
checkpoints. Neither setup nor the launcher accepts them on your behalf.

## Credits

This tool would not be possible without the following open-source projects,
technologies, and the people behind them:

- [vLLM](https://github.com/vllm-project/vllm) for model serving and inference.
- [LiteLLM](https://github.com/BerriAI/litellm) for the OpenAI-compatible proxy
  and model routing.
- [NVIDIA](https://www.nvidia.com/) for GPU computing, the
  [NGC vLLM images](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/vllm),
  and [NVIDIA Container Toolkit](https://github.com/NVIDIA/nvidia-container-toolkit)
  for GPU access from containers.
- [Docker](https://www.docker.com/) for the backend container runtime.
- [PyYAML](https://github.com/yaml/pyyaml) for YAML configuration parsing.
- [Hugging Face](https://huggingface.co/) and the upstream model authors for
  model distribution, weights, tokenizers, and configurations, subject to each
  model's license and access conditions.

For the models and variants in the example configuration, we also thank:

- [Qwen](https://huggingface.co/Qwen) for the Qwen inference and coding models.
- [Meta](https://huggingface.co/meta-llama) for Llama and Llama Guard.
- [Mistral AI](https://huggingface.co/mistralai) for Mistral.
- [DeepSeek](https://huggingface.co/deepseek-ai) for DeepSeek Coder.
- [BAAI](https://huggingface.co/BAAI) for BGE embeddings and rerankers.
- [Snowflake](https://huggingface.co/Snowflake) for Arctic embeddings.
- [Cross-Encoder contributors](https://huggingface.co/cross-encoder) for the
  multilingual mMARCO reranker.
- [Intel](https://huggingface.co/Intel) for the AutoRound-quantized Qwen variant.

Thank you to their maintainers and communities. Naming these projects does not
imply affiliation, sponsorship, or endorsement.

## Disclaimer

This software is provided **as is**, without warranty of any kind, as described
in the [MIT license](LICENSE). You are responsible for reviewing configuration,
testing your deployment, and deciding whether it is suitable for your use.

- **Third-party software:** This project integrates with third-party software
  and services, including LiteLLM, vLLM, Docker, NVIDIA container images,
  Python packages, model providers, and operating-system packages. Security
  incidents, vulnerabilities, supply-chain compromises, licensing changes,
  and operational failures affecting those components may affect systems,
  environments, or deployments managed by this project. References to upstream
  software, versions, advisories, mitigations, example configurations, or
  compatibility guidance do not constitute an audit, certification,
  endorsement, or security guarantee of those components.

- **Operational risk:** Starting models consumes GPU memory, system memory,
  disk space, power, and network bandwidth. Resource checks do not guarantee
  successful loading, stability, or performance.
- **Data and availability:** Stopping services interrupts requests. Recreating
  containers removes container-local data, and log cleanup removes diagnostic
  history. Back up important data and review commands before running them.
- **Security and privacy:** You are responsible for authentication, network
  exposure, access controls, and protecting prompts, responses, credentials,
  and logs. Do not assume the proxy's API authentication protects its admin UI.
- **Model behavior:** Outputs may be inaccurate, unsafe, or unsuitable for your
  application. Guard and judge models do not guarantee safety or correctness;
  evaluate them independently and use appropriate human oversight.
- **Third-party terms:** Model licenses, provider terms, and applicable laws
  remain your responsibility. This project is not affiliated with LLMStack
  (llmstack.ai / Promptly), and naming upstream projects does not imply their
  endorsement.

To the extent permitted by applicable law, the authors and contributors are
not liable for damages arising from use of this software. See the
[license](LICENSE) for the governing warranty and liability terms.
