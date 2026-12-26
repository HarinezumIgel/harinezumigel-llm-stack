# harinezumigel-llm-stack

<p align="center">
  <img src="https://raw.githubusercontent.com/HarinezumIgel/RAG-LCC/main/docs/assets/AI_Igel.png" alt="Hedgehog mascot" width="160">
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Built with Bash](https://img.shields.io/badge/Built%20with-Bash-4EAA25?logo=gnubash&logoColor=white)](https://www.gnu.org/software/bash/)
[![Built with Docker](https://img.shields.io/badge/Built%20with-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Built with Caddy](https://img.shields.io/badge/Built%20with-Caddy-1F88C9)](https://caddyserver.com/)
[![Built with Unix Domain Sockets](https://img.shields.io/badge/Built%20with-Unix%20Domain%20Sockets-4A5568)](https://docs.python.org/3/library/socket.html)
[![Powered by NVIDIA](https://img.shields.io/badge/Powered%20by-NVIDIA-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Built with vLLM](https://img.shields.io/badge/Built%20with-vLLM-7C3AED)](https://github.com/vllm-project/vllm)
[![Built with LiteLLM](https://img.shields.io/badge/Built%20with-LiteLLM-FF6F61)](https://github.com/BerriAI/litellm)
[![Built with PyYAML](https://img.shields.io/badge/Built%20with-PyYAML-2C8EBB)](https://github.com/yaml/pyyaml)

Manage a containerized [LiteLLM](https://github.com/BerriAI/litellm) proxy behind
a containerized [Caddy](https://caddyserver.com/) HTTP(S) ingress, plus
[vLLM](https://github.com/vllm-project/vllm) Docker backends with one CLI.
Select models or groups, check configuration, monitor startup, and inspect logs.
Your host architecture, GPU, and driver must support the selected vLLM image.
Other Linux distributions could also work, but require testing and compatible
Caddy, LiteLLM, and vLLM images.

**This version has been tested on a NVIDIA DGX Spark**

Please let me know if you manage to run it on
another Linux distribution. .
Setup also installs [test_configured_models.py](#test_configured_modelspy)
for sequential API smoke tests through LiteLLM.

## Contents

- **Overview:** [Recent changes](#recent-changes) · [Quick commands](#quick-commands) ·
  [RAG example](#use-case-experiment-with-rag-encoders-and-rerankers) ·
  [Screenshots](#screenshots)
- **Set up:** [Architecture](#components-at-a-glance) ·
  [Install](INSTALL.md) ·
  [Configure](#configure-the-deployment) · [Qwen4](#qwen4)
- **Operate:** [Run and switch workloads](#run-and-switch-workloads) ·
  [CLI reference](#cli-reference) · [test_configured_models.py](#test_configured_modelspy) ·
  [Troubleshooting and safety](#troubleshooting-and-safety)
- **Project:** [Security incident](#litellm-october-2026-incident) ·
  [Development](#development-and-project-information) · [Credits](#credits) ·
  [Disclaimer](#disclaimer)

## Recent changes

Since the last GitHub update:

- **Architecture:** clients connect to containerized Caddy over HTTPS by default
  (HTTP is optional). Caddy connects to containerized LiteLLM over a Unix socket;
  LiteLLM connects to network-isolated vLLM containers over per-model sockets.
- **Persistent Caddy CA:** setup prepares a configurable private CA directory.
  The launcher preserves and verifies the CA across recreation and reinstalls,
  restores a missing working pair, and prints the certificate fingerprint.
- **Configuration checks:** `--check-config` validates settings and checks vLLM,
  LiteLLM, and Caddy images and available updates without starting services or
  downloading assets.
- **Installation:** `python3 setup.py` installs and configures the stack.
  Reinstallation requires `DELETE`, backs up configuration, and retains logs,
  sockets, and Caddy's CA data.
- **Other updates:** Qwen4 FP8 and Rust frontend support, safer container reuse,
  model-test previews, image-update guidance, log cleanup, and configuration
  and error-reporting improvements.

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
`--group rag` applies the command to that group's models, Caddy and LiteLLM.
The example defines two RAG groups: `rag` uses Qwen2.5-14B and BGE;
`rag_old` uses Mistral, Snowflake, and mMARCO. Both include Guard, Judge,
and both services. The `code_assistence` group selects Qwen4 (`coder`) and both services:

```yaml
model_groups:
  rag: [inference, guard, judge, bge-m3, bge-reranker-v2-m3, caddy, litellm]
  rag_old: [inference_old, guard, judge, mmarco-reranker, snowflake-embedder, caddy, litellm]
  code_assistence: [coder, caddy, litellm]
  caddy_litellm: [caddy, litellm]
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
![RAG group startup and memory check](assets/pics/Start_Group.png)

### Status of running models and Caddy / Litellm
![Model status](assets/pics/Status.png)

### Stopping the RAG group
![RAG group shutdown](assets/pics/Stop.png)

### Checking configuration
![Configuration check](assets/pics/Config_Check.png)

### View logfile of running models and Caddy / Litellm
![Configuration check](assets/pics/LiteLLM_Log.png)


## Legal
>  **Important** Provided **as is**, without warranty. Read the [disclaimer](#disclaimer)
> before use and validate before production deployment.
> This project is not affiliated with LLMStack (llmstack.ai / Promptly).

## Security
> LiteLLM exposes an admin UI at `/ui`. Restrict access; API authentication
> alone may not protect it. See the [security guidance](SECURITY.md#litellm-admin-ui).
>
> Model-provided code can increase host exposure, and Docker privileged mode
> is not supported by this launcher. Review the [model security settings](SECURITY.md#model-remote-code-and-container-privileges)
> before enabling remote code.

## LiteLLM October 2026 Incident

For detailed discussion of the LiteLLM October 2026 compromise,
forensic indicators, audit records, and project-specific mitigations,
see:
- [Project-specific mitigations and incident response](security_incidents/litellm-oct-2026.md)


Related LiteLLM security resources:

- [Upstream advisory](https://docs.litellm.ai/blog/security-incident-oct-21-2026)
- [Upstream investigation](https://docs.litellm.ai/blog/security-incident-oct-21-2026-attack-chain)

## Components at a glance

The CLI reads `config/env` and `config/config.yaml` and starts network-isolated
vLLM containers with per-model Unix sockets. LiteLLM uses those sockets; a
host-networked Caddy container provides HTTP(S) ingress. Configure and verify
host firewall rules independently. See the [architecture chart](ARCH_CHART.md)
for the request path and the host-side orchestrator.
Model files must be downloaded separately.
Review [Docker and UFW security](SECURITY.md#critical-security-note-on-docker--ufw).

## Installation

From the repository root, run as your normal user:

```bash
python3 setup.py
```

At the installation-root prompt, accept `/opt/hls_llm_stack` or enter an absolute
path ending in `hls_llm_stack`, at least two directories below `/`. The example's
`INSTALL_ROOT` provides the suggestion; setup saves your selection in the
installed environment without editing the checkout's examples.
Invalid paths are rejected before installation changes and checked again before
deletion. `--configure-only` rejects invalid or mismatched installation roots.
It cannot relocate an installation.
`setup.py` stays in the checkout; only runtime scripts are copied into the
installation. To reconfigure, run from the repository root:

```bash
python3 ./setup.py --configure-only \
  --install-root /opt/hls_llm_stack
```

Substitute your installation root. The wizard suggests current
installed settings, not checkout defaults. Without `--install-root`,
`--configure-only` uses `INSTALL_ROOT` from the checkout's `config/env.example`.
Setup requires an explicitly entered Caddy bind IP (`CADDY_BIND_HOST`).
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

Run both commands as your normal user, without `sudo`; root is rejected before
configuration is read. Some operations may separately request sudo when needed.

**Deployment configuration is in `$INSTALL_ROOT/config/`**; the checkout's
`config/` directory contains example files. Paths below use the default root;
substitute your chosen root if different.

## Configure the deployment

vLLM starts with Docker networking disabled and a per-model Unix socket. LiteLLM
also uses Docker's `none` network; Caddy uses host networking. vLLM containers
require private IPC and do not support privileged mode.
The supplied Qwen4 entry uses the Rust frontend. The frontend must support
`--uds`; startup fails if the image does not support the configured socket.
Backend containers run as the launching user; model files and the configured
cache must be accessible to that user. The cache is also mounted at
`/tmp/hls-hf-cache` and exposed as `HF_HOME`. New backend containers set
`HF_HUB_OFFLINE=1`, so Hugging Face model dependencies, including speculative
draft models, must already be available locally. Existing containers must be
recreated to receive this setting.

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
- **`env` defines deployment values:** the proxy bind address, secrets, host paths, and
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
- Choose a `VLLM_DOCKER_IMAGE` compatible with your host; check `nvidia-smi`
  and the image's requirements rather than assuming the example tag fits.
  It applies to all models unless `model_info.docker_image` overrides it.
  Pin it with `@sha256:...`, as in the example, so a moved tag cannot silently
  change the selected image. Docker verifies the manifest and layer digests;
  a separate checksum implementation is unnecessary. See
  [backend image verification](SECURITY.md#nvidia-backend-image-pinning).
- Replace **both** placeholder keys: `LITELLM_MASTER_KEY` authenticates clients
  to the proxy; `LOCAL_VLLM_API_KEY` authenticates proxy-to-backend requests.
- The example specifies a LAN IP for Caddy ingress. Replace it with
  your host's IP, or use `CADDY_BIND_HOST=127.0.0.1` for host-local clients.

**Example: Copilot connects over the LAN; LiteLLM and vLLM run on the same
target host (`192.168.100.50`).**

```dotenv
CADDY_BIND_HOST=192.168.100.50
CADDY_HTTP_PORT=4000
CADDY_HTTPS_PORT=4443
CADDY_INGRESS_MODE=https
```

Configure Copilot's API base URL as `https://192.168.100.50:4443/v1`, trust
the Caddy root certificate on the client, and use your `LITELLM_MASTER_KEY`
for authentication. See the [architecture chart](ARCH_CHART.md) for the
request path and orchestrator control plane.

`CADDY_BIND_HOST` must be a specific IP for HTTPS, not a wildcard. Allow only
intended clients through the firewall. Caddy blocks LiteLLM's `/ui` by default.

#### Caddy listeners and image

- `CADDY_INGRESS_MODE` is `https` (default), `http`, or `both`. HTTP exposes
  credentials and requests in plaintext; `both` does not redirect HTTP to HTTPS.
- Setup prompts for both ports, requires an explicit mode, and displays the
  resulting URLs. The example uses ports 4000 (HTTP) and 4443 (HTTPS). Check the
  installed `config/env` for the chosen mode and open only its enabled ports.
- `CADDY_ALLOW_UI` defaults to `false` and `CADDY_MAX_REQUEST_MB` to `256`.
  Increase the request limit if large-context or multimodal requests need it.
- Download the pinned `CADDY_DOCKER_IMAGE` explicitly; startup never pulls it.

#### Caddy CA directory

Caddy creates an internal CA on first HTTPS startup. The launcher saves its
`root.crt` and `root.key` outside the installation. The suggested `CADDY_CA_DIR`
is `${HOME}/.local/share/hls-caddy-ca${INSTALL_ROOT}`, giving each installation
a separate directory. An empty setting selects a private per-installation
directory in the user's home.

Setup uses an existing configured directory. If it is missing, setup shows the
path and lets you accept it or choose another absolute directory outside
`INSTALL_ROOT`. The installer and configuration wizard prepare the directory
for all listener modes, creating missing parents and requesting sudo if needed.

The launcher stops if the directory is missing; `--check-config` reports missing
or unsafe directories. After changing the setting, prepare the new directory
with mode `0700` and ownership by the launching user, or run the installer
(reinstallation replaces the configuration after confirmation). Both CA files
must be user-owned with mode `0600`.

#### Client trust and CA persistence

After the first HTTPS startup, the public CA certificate is
`<CADDY_CA_DIR>/root.crt` on the server. Check the installed `config/env` for
the selected `CADDY_CA_DIR`; with the suggested setting, the certificate is
`${HOME}/.local/share/hls-caddy-ca${INSTALL_ROOT}/root.crt`. The launcher also
prints its path and SHA-256 fingerprint on Caddy startup.

Copy **only `root.crt`** to each HTTPS client over a trusted channel and install
it in the trust store used by that client or application. Otherwise, TLS
certificate verification will fail. Trusting this CA allows it to authenticate
certificates for that client, so verify the fingerprint before installing it:

```bash
openssl x509 -in /path/to/root.crt -noout -fingerprint -sha256
```

Keep `root.key` private and backed up securely; never distribute it.

On startup the launcher compares the saved pair with Caddy's CA; a mismatch
stops startup. If Caddy's copy is missing, the saved pair is restored before
launch. The launcher generates `$INSTALL_ROOT/Caddy/Launcher_Caddyfile` and
keeps Caddy's working state in `$INSTALL_ROOT/Caddy/data`; both and a custom
CA directory setting are preserved on reinstalls. The Caddyfile is regenerated
from the configured settings; do not edit it directly.

Starting Caddy or LiteLLM checks for a conflicting systemd user listener and
stops it if present; inability to verify it blocks startup.

#### Backend configuration

vLLM backends use individual sockets derived from `model_name`; no backend
ports or `*_API_BASE` variables are needed. The launcher expands env references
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
| `model_groups` | Named, ordered lists of model names, CLI aliases, `caddy`, or LiteLLM targets; no nesting or `all` |
| `litellm_settings.keep_alive` | Positive number of seconds, exported as `AIOHTTP_KEEPALIVE_TIMEOUT` |
| `litellm_settings.debug` | Enable proxy debug output; defaults to false, with `set_verbose` as a fallback when `debug` is omitted |
| `litellm_settings.detailed_debug` | Enable detailed proxy debug output; defaults to false |
| `router_settings.model_group_alias` | Map API aliases to configured model names; separate from CLI aliases |
| `general_settings.master_key` | LiteLLM client authentication; use `os.environ/LITELLM_MASTER_KEY` |

`litellm_params` supplies the backend `model` and `api_key`, plus LiteLLM
request settings such as `request_timeout` and `num_retries`. The socket
integration supplies the backend `api_base`; the example does not need a TCP
address. Other proxy settings are interpreted by the installed LiteLLM version,
not forwarded as vLLM command-line options.

#### Qwen4

The Qwen4 example adapts the [DGX Spark FP8 vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=dgx_spark_gb10&variant=default).
Its CLI name is `qwen4-35b-a3b-fp8`, with alias `coder`; it is separate from
the `inference` model in the `rag` group. The directory name is not a CLI model name.

##### Downloads and security

Download the complete checkpoint separately into
`$MODEL_ROOT/Qwen4-35B-A3B-FP8` (default `/opt/models/Qwen4-35B-A3B-FP8`).
Review and accept the applicable image and model license terms before downloading.
Pull the image pinned in the installed `model_info.docker_image` override, for example:

```bash
docker pull \
  docker.io/vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
```

Pulling the image does not download the checkpoint. Privileged access and remote
code default to disabled, but this checkpoint requires
`model_info.trust_remote_code: true`. Review its code and dependencies and assess
the risks before enabling it; the declared requirement blocks startup while it
remains false. Recreate existing containers after changing the setting.

##### Memory and readiness

The example uses the Rust frontend, FP8 weights/cache, one active sequence, and
a 0.75 GPU memory budget. Its explicit 1,048,576-token context cannot automatically
shrink to fit. Full-context fit on GB10 is unverified; stop other models and
monitor memory. NVFP4 KV cache is unsupported on GB10.

Like the other models, Qwen4 leaves `engine_ready_timeout_s` unset to use its
image's vLLM default. This is separate from the launcher's readiness monitor
(900 seconds by default) and `test_configured_models.py`'s startup timeout.
The example disables speculative decoding for Qwen4.

##### Start Qwen4

After downloading both assets and reviewing/enabling the required remote-code
setting, preview and start:

```bash
harinezumigel-llm-stack coder --start --dry-run
harinezumigel-llm-stack coder --start
```

##### Example configuration

The following entry matches [config.yaml.example](config/config.yaml.example).
It is shown for reference: edit the existing entry rather than adding a duplicate
model or a second `model_list` key. Installed configuration may differ.

```yaml
model_list:
  - model_name: qwen4-35b-a3b-fp8
    litellm_params:
      litellm_provider: openai
      model: openai/qwen4-35b-a3b-fp8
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
      use_rust_frontend: true
      tensor_parallel_size: 1
      max_model_len: 1048576
      disable_flashinfer_autotune: true
      attention_backend: flashinfer
      context_length: 1048576
      max_input_tokens: 786432
      max_output_tokens: 262144
      gpu_memory_utilization: 0.75
      max_num_seqs: 1
      dtype: auto
      generation_config: auto
      # This checkpoint requires remote code; review it before opting in.
      trust_remote_code: false
      # Startup checks this requirement; it is not a safety audit.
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

**Names matter:** `model_info.alias` is a case-sensitive CLI shortcut and must
be unique. It does not rename an API model. With this entry, vLLM serves
`qwen4-35b-a3b-fp8`, LiteLLM routes `openai/qwen4-35b-a3b-fp8`, and API clients
request `"model": "qwen4-35b-a3b-fp8"` even when it was started as `coder`.

#### Memory budgets

These are hardware-dependent starting values, not universal sizing rules.
The supplied `rag` group budgets 0.35 for inference, 0.16 for Guard, 0.20 for
the judge, and 0.03 each for embeddings and reranking (0.77 total; the
small mmarco reranker uses 0.015).
`rag_old` totals 0.675 with Mistral at 0.27. The alternative `coder_old` uses
0.90, while Qwen4 `coder` uses 0.75. Fractions are GPU memory budgets, not
compute limits.
Weights, KV cache, context size, concurrency, and unified-memory behavior all
affect whether the models actually fit.

#### Proxy authentication

Keep proxy authentication configured at the YAML top level:

```yaml
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
```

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
    - caddy
    - litellm
  rag_old:
    - inference_old
    - guard
    - judge
    - mmarco-reranker
    - snowflake-embedder
    - caddy
    - litellm
  code_assistence:
    - coder
    - caddy
    - litellm
  caddy_litellm:
    - caddy
    - litellm
```

Members are configured model names, aliases, `caddy`, or LiteLLM targets. Nested groups
and `all` are not allowed. Selection is ordered, with duplicates removed in
first-seen order. Positional models and `--group` cannot be combined.
Group actions follow the declared members and order. Starting a single model
does not start Caddy or LiteLLM.

#### Additional configuration keys

The launcher validates these required `model_info` values:

| Field | Accepted value |
|---|---|
| `context_length`, `max_input_tokens`, `max_output_tokens` | Positive integers |
| `gpu_memory_utilization` | Number greater than 0 and at most 1 |
| `model_dir` | Nonempty directory name under `MODEL_ROOT`; required for startup |

`max_input_tokens` and `max_output_tokens` are launcher metadata; they are not
passed as vLLM command-line options and are not compared for vLLM container
reuse. They do not by themselves enforce a backend request limit.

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
| `privileged` | Privileged-container setting; the launcher rejects it and does not add `--privileged` |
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
conflicting parsers are rejected.

#### Configuration / container differences

- **Comparison:** reused containers keep their original settings. The launcher
  compares runtime settings with Docker's stored configuration and records
  setting presence and fingerprints in a container label. Added, removed, and
  changed settings, including structured values, are listed. API-key changes
  are identified without displaying their values; other recognized credential
  fields are also redacted. Descriptive metadata is excluded, and the running
  process itself is not inspected.
- **Security:** starts and dry-runs warn when `privileged` or
  `trust_remote_code` is enabled in configuration or a reused container;
  security-related differences are shown in red on supported terminals.
  Both default to disabled. Privileged mode is prohibited by socket isolation.
- **Reuse:** any differing or unverifiable runtime setting blocks reuse; an
  already-running container is not stopped automatically. Containers without
  the runtime-settings record must be reviewed and recreated once.
- **Recreation:** differences include a model-specific `--start --recreate`
  command and a `rebuild: true` reminder when needed. Warnings explain whether
  recreation enables or disables a security risk; container-local data is lost.

#### Speculative decoding

The example explicitly configures n-gram speculative decoding for several LLMs,
using five draft tokens and prompt lookup lengths 2–4. Qwen3.8 uses MTP-3;
Qwen3 Coder and Qwen4 do not configure speculative decoding. Embedding and
reranking models do not use it. Verify the selected entry's
`speculative_config` before assuming a draft method is active. The launcher
forwards `model_info.speculative_config` as JSON to `--speculative-config`;
set it to `null` to disable forwarding.
After recreating a container, check the vLLM engine startup log for a non-`None`
`speculative_config`; support and performance depend on the selected vLLM image
and workload.

#### Generation defaults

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

This includes `caddy` and `litellm` in both groups, so switching restarts both
services. To keep them up, omit both from those groups and manage them with
`--group caddy_litellm --start/--stop` or their individual targets.
LiteLLM can list configured models whose backends are currently stopped;
requests to those backends will fail.

If you have other models running, stopping `rag` alone will not free their
memory. Inspect `all --ps`, or deliberately stop the whole configured stack:

```bash
harinezumigel-llm-stack all --stop --dry-run
harinezumigel-llm-stack all --stop
```

`caddy --stop` and `litellm --stop` stop only their selected containers;
`all --stop` stops both before the configured vLLM models. No selected service
is started implicitly. Caddy and LiteLLM support `--start --recreate` and
individual `--stream-log` commands. Recreation removes the old container and
its Docker logs but preserves Caddy's CA data. Neither container automatically
restarts after reboot.

### Startup, reuse, and failures

- Grouped `--start --recreate` validates the entire selection first, then stops
  all running vLLM containers belonging to the selected models, including
  matching containers with other network configurations, before checking the
  combined new memory budget and starting replacements sequentially. Containers
  outside the selection are untouched.
  If the memory check fails, selected backends remain stopped. LiteLLM is
  restarted only if included in the selection.
- Startup validates the selection, starts backends sequentially, and waits for
  HTTP `/health` over the Unix socket to return 200. Docker's `running` state
  alone is not readiness. Already healthy reused backends do not replay old logs.
  Single-model `--stream-log` follows logs instead of bounded monitoring.
- Caddy and LiteLLM startup show their bind mount source, destination, and
  read-only or read-write access, including during dry runs.
- `--startup-timeout SECONDS` sets a per-backend deadline (default 900).
  `--quiet` suppresses routine startup logs, not progress or failure diagnostics.
- Failure or timeout stops the sequence with an error, diagnostics, a startup
  summary and a nonzero exit. Earlier starts remain running; later targets are
  not started and are reported as not loaded. Ctrl+C stops monitoring/further
  starts and leaves backends running (exit 130).
- LiteLLM reuses its container only when its configuration, keys, image,
  listener address and isolation settings match. A fingerprint mismatch can
  reflect changes to configured models, LiteLLM settings, referenced
  environment values, the image, or socket integration. Review changes and use
  `litellm --start --recreate` to apply them; this also works in a group and
  does not require a proxy `rebuild` setting. The proxy mounts `config/config.yaml`
  directly; it must include `hls_litellm_socket.socket_handler` in
  `litellm_settings.callbacks`. Recreate the proxy after changing the file.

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
command below selects one backend without starting Caddy or LiteLLM.
All four names also work as LiteLLM API aliases after restarting the proxy to
reload its configuration.

| Task | Command |
|---|---|
| Start an embedding encoder by CLI alias (Snowflake) | `harinezumigel-llm-stack snowflake-embedder --start` |
| Start a cross-encoder by CLI alias (mMARCO) | `harinezumigel-llm-stack mmarco-reranker --start` |
| Start the BGE embedding encoder by CLI alias | `harinezumigel-llm-stack bge-m3-embedder --start` |
| Start the BGE cross-encoder by CLI alias | `harinezumigel-llm-stack bge-reranker --start` |
| Select several backends without a group | `harinezumigel-llm-stack inference guard judge --start` |
| Wait for one backend with bounded startup logs | `harinezumigel-llm-stack inference_old --start --startup-logs` |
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
backend startup readiness, and separate Caddy and LiteLLM container states.
Caddy's configured ingress mode and bind addresses are shown, not checked for
current health. LiteLLM readiness is not yet checked. Unrelated containers are
excluded.

Startup displays running-model connections before the startup summary; `--status`
shows the same grouped details: the published LiteLLM API base, model name,
Docker log file, and backend Unix socket. Backend sockets are not TCP-published.
The API base is configured connection information, not a current health check.

Use `--check-config` alone to check the YAML, known model fields, environment
references, groups, and locally available effective
Docker images for vLLM models, LiteLLM, and Caddy without starting services.
Each model uses its image override or `VLLM_DOCKER_IMAGE`; the shared variable
must still be defined. Missing images are errors with a manual pull command.
Registry digest differences or failed checks are warnings. Tag discovery checks
supported NGC and Docker Hub image families, Docker Hub semantic-version tags,
and stable GHCR semantic versions; GHCR candidates are version-ordered because
the registry does not provide tag publication times. Suggestions are filtered
by platform, but do not establish model or GPU compatibility. If tag discovery
cannot resolve a reference or registry response, it shows a note and omits
suggestions; this does not block the configuration check. Registry checks
require network access and Docker Buildx; they do not pull images.
Before each set of `docker pull` suggestions, the check reminds you to review
and accept the image publisher's license terms and any required access agreement.
It does not accept licenses or prompt for acceptance.
When no newer matching tags are found, the note lists the filters applied:
tag-family pattern, publication after the configured tag, and exclusion of
nightly tags. Docker OS/architecture is listed only when newer family-matching
tags were inspected for platform support. These filters do not verify model
or NVIDIA driver compatibility.

`--status` runs the configuration check and continues even if it reports issues.
Unavailable image-tag discovery alone does not trigger its configuration-issues
warning; use `--check-config` to see tag-discovery details.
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

Starts are monitored by default, except single-model `--stream-log`, which
follows logs instead.
The test-script column describes actual tests; `--preview` checks configuration,
images, and local files without starting services or making API requests.

### Logs

- **View:** `--show-log` shows saved history; add `--tail N` to limit it.
  Model names and aliases are accepted. `all --show-log` lists paths instead
  of merging logs. Caddy and LiteLLM output lines are labeled with their
  service names. JSON-escaped stack traces are expanded.
- **Follow:** `--stream-log` means `--show-log --follow`; do not combine them.
  Follow one target at a time. Backend streams start at the latest container run
  and continue with new output. Neither viewing nor following deletes logs.
- **Startup:** new, recreated, or restarted containers show logs from the current
  start; already-running containers retain recent history in the startup display.
  Starts without streaming print follow commands for selected targets, including
  LiteLLM when selected. Dry-runs omit these hints.
- **Display:** startup summaries and follow hints are grouped by model mode, with
  LiteLLM under Proxy. Missing mode and `chat` display as Inference; other modes
  retain their category. First-selection order is preserved within the display,
  without changing startup order. Headings use `HLS_ACCENT_COLOR` (cyan by
  default) and respect `NO_COLOR` and non-interactive output.

### Clean logs

Use `--clean-log` with a model name or alias, a group, `caddy`, `litellm`, or `all`:

```bash
# Preview cleanup for the selected group without changing any files.
harinezumigel-llm-stack --group rag --clean-log --dry-run

# Clean only the selected group's logs.
harinezumigel-llm-stack --group rag --clean-log

# Other selections:
harinezumigel-llm-stack guard --clean-log
harinezumigel-llm-stack caddy --clean-log
harinezumigel-llm-stack litellm --clean-log
harinezumigel-llm-stack all --clean-log
```

- **vLLM backends:** truncate the managed Docker log files; containers are not
  stopped, removed, or recreated. Docker retains the files, so they are listed
  again on later runs; empty logs are reported as `Already empty`. Checking
  and truncating them requires sudo, including for a dry run. Cleanup
  stops on symlinks in the log path or its parent directories.
- **Caddy:** truncate its managed Docker log. The cleanup heading identifies
  the service while retaining the verified container ID.
- **LiteLLM:** truncate the managed container's Docker log. Legacy
  `litellm_*.log` files are left untouched.
- **Groups:** clean only the selected members' logs. Proxy logs are included
  only if the corresponding `caddy` or `litellm` target is a member.
- **`all`:** clean configured vLLM backend, Caddy and LiteLLM logs.

Docker cleanup truncates only the current log; rotated Docker logs remain.
Cleanup deletes diagnostic history, not model weights or configuration. Services
are not restarted; running backends can immediately write new log entries.
Preview with `--dry-run` and save any logs you need before cleaning.

### Call the proxy

With the `rag` group running, replace the example host IP and placeholder key
with your own:

```bash
curl --cacert PATH_TO_CADDY_ROOT_CERT https://192.168.100.50:4443/v1/chat/completions \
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

# Preview proxy and model recreation, then recreate and test after confirmation.
test_configured_models --recreate --preview
test_configured_models --recreate
```

| Option | Purpose |
|---|---|
| `--preview` | Show the plan without service changes; also works with `--recreate` |
| `--models NAME_OR_ALIAS ...` | Select models; defaults to all configured models |
| `--recreate` | Recreate Caddy, LiteLLM and selected model containers; requires confirmation and top-level `rebuild: true` for models |
| `--startup-timeout SECONDS` | Startup deadline; default 1800 seconds |
| `--max-tokens COUNT` | Maximum generated tokens; default 1024, capped by each model's output limit |

Recreation deletes container-local data and Docker logs, not mounted model files
or Caddy's CA data.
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
| Configuration changes ignored | Recreate LiteLLM for proxy routing or API-alias changes. Recreate affected vLLM containers when their startup settings change. |
| Proxy cannot start | Check both local images, Caddy and LiteLLM logs, the systemd user manager, and the bind address. |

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
- Use strong keys, restrict config/backup permissions, and protect the Caddy
  listener and `/ui` (blocked by default; `CADDY_ALLOW_UI=true` enables it).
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
`src/harinezumigel-llm-stack.py`. Lifecycle operations are split across the
`hls_stack_*.py` runtime modules, with shared data models and utilities in
`hls_stack_support.py`; `hls_selection.py`, `hls_startup.py`, `hls_preflight.py`,
and `hls_terminal.py` provide selection, monitoring, GPU/image checks, and
terminal presentation. `CaddyTLS` in `hls_caddy_tls.py` manages the Caddy CA
paths, permissions, persistence, and fingerprints.

From your existing checkout root:

```bash
python3 -m venv .venv
.venv/bin/pip install pyyaml pytest
PYTHON=.venv/bin/python ./run_tests.py
```

> [!IMPORTANT]
> Tests create and delete temporary files and directories and are not
> sandboxed. Python checks `TMPDIR`, `TEMP`, and `TMP`, then system locations
> such as `/tmp`. Use a disposable VM or container for stronger isolation.
> `run_tests.py` prints a warning and its default temporary directory at startup.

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
- [Caddy](https://caddyserver.com/) for HTTP(S) ingress and internal TLS.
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
