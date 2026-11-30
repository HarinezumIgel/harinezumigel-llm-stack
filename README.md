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

## Contents

- [Screenshots](#example-starting-group-rag-with-pre-flight-memory-check)
- [LiteLLM security incident](#litellm-october-2026-incident)
- [RAG use case](#use-case-experiment-with-rag-encoders-and-rerankers)
- [Components at a glance](#components-at-a-glance)
- [Installation and requirements](#install-from-any-checkout-location)
- [Configure the deployment](#configure-the-deployment)
- [Run and switch workloads](#run-and-switch-workloads)
- [CLI reference](#cli-reference)
- [Troubleshooting and safety](#troubleshooting-and-safety)
- [Development and project information](#development-and-project-information)
- [Credits](#credits)
- [Disclaimer](#disclaimer)

## Example starting group "rag" with pre-flight memory check
![Project status](pics/start_group.png)

## Status of running models
![Project status](pics/Status.png)

## Stopping group rag
![Project status](pics/Stop.png)

Manage a host-based [LiteLLM](https://github.com/BerriAI/litellm) proxy and
[vLLM](https://github.com/vllm-project/vllm) backends in NVIDIA GPU-enabled Docker
containers through one Python CLI. Clients use an OpenAI-compatible API; the
launcher handles model selection, container reuse, startup monitoring, and logs.

This is not limited to NVIDIA DGX Spark: your host architecture, GPU, and driver
must support the selected NVIDIA NGC vLLM image.

## LiteLLM October 2026 Incident

For detailed discussion of the LiteLLM October 2026 compromise,
forensic indicators, audit records, and project-specific mitigations,
see:
- [Project-specific mitigations and incident response](security_incidents/litellm-oct-2026.md)


Related LiteLLM security resources:

- [Upstream advisory](https://docs.litellm.ai/blog/security-incident-oct-21-2026)
- [Upstream investigation](https://docs.litellm.ai/blog/security-incident-oct-21-2026-attack-chain)

## Use case: experiment with RAG encoders and rerankers

Imagine you have a RAG system and want to compare embedding encoders and
rerankers. You will define a group for each combination in `config.yaml`.

Both groups also include the LLMs: Qwen2.5-14B (inference), Guard, Qwen2.5-7B
(judge), and LiteLLM entries. The alternative `rag_old` group uses Mistral as
`inference_old`.
They are configured in `model_groups`:

```yaml
model_groups:
  rag: [inference, guard, judge, bge-m3, bge-reranker-v2-m3, litellm]
  rag_old: [inference_old, guard, judge, mmarco-reranker, snowflake-embedder, litellm]
```

Then run simply with --start which will create not existing containers.
Start a group to create and start any backend containers that do not exist yet.
The launcher reuses those containers on later starts; stopping them does not
delete them.

**`--start` creates a model's container if it does not exist, then starts it.**
If the container already exists, it is reused: stopped containers are started,
and running containers are left running.

```bash
# Create and start the BGE-based RAG group the first time.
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
|   8005 -> [vLLM: Coder]  (alternative workload)         |
|              |                                          |
|       NVIDIA GPU / shared memory                        |
|       Model files mounted from /opt/models              |
|                                                         |
| harinezumigel-llm-stack CLI                             |
|   reads config/env + config/config.yaml                 |
|   manages Docker backends and the host LiteLLM process  |
+---------------------------------------------------------+
```

[SECURITY.md](SECURITY.md) explains why this setup was chosen.
> ❗ **Important**
>
> Read [Critical Security Note on Docker & UFW](SECURITY.md#critical-security-note-on-docker--ufw)
> for instructions on how to restrict access.

The CLI is the control tool, not part of the inference request path. LiteLLM
routes requests to the selected backend model; it does not automatically run a
guard/inference/judge pipeline. That orchestration belongs to the client app.
The backends above illustrate configured choices, not models that must all run
together. Named groups select which services to manage.

> ❗ **Important** Provided **as is**, without warranty. Read the [disclaimer](#disclaimer)
> before use and validate before production deployment.
> This project is not affiliated with LLMStack (llmstack.ai / Promptly).
> LiteLLM serves an admin UI at `/ui`; do not assume API authentication hides
> that route. Restrict network access or block it at a reverse proxy.

> ❗ **Important**
> The launcher does not download models. Download the **complete model files**
> to `/opt/models` first, including weights, tokenizer, and configuration files.

Use the directory names in the
[model-files example](#env-guide-urls-ports-secrets-and-host-settings).

## Install from any checkout location

### Requirements

- Python 3.10+ and [PyYAML](https://pyyaml.org/). The installer's pinned
  LiteLLM wheel selector supports Linux glibc/musl on arm64/amd64;
  other Unix hosts are not automatically supported.
- Docker with NVIDIA Container Toolkit and working GPU passthrough
  (`--gpus all`); `nvidia-smi` available on the host.
- An NVIDIA GPU, driver, and CPU architecture compatible with your chosen
  `VLLM_DOCKER_IMAGE`. NGC access / registry authentication may be required.
- Complete model files downloaded under `MODEL_ROOT`, with any upstream access
  requirements and licenses satisfied.
- LiteLLM installed in its own virtual environment (the installer sets this up).

Choose any checkout directory; no specific checkout location
is required:

```bash
git clone https://github.com/Harinezumigel/harinezumigel-llm-stack.git "$HOME/harinezumigel-llm-stack"
cd "$HOME/harinezumigel-llm-stack"
./install.sh
```

If already cloned elsewhere, run `./install.sh` from that repository root.
All repository-relative commands below assume that root, whatever its location.
The installer copies the launcher and runtime helper modules into
`/opt/litellm/src` and links `~/.local/bin/harinezumigel-llm-stack` to
`/opt/litellm/src/harinezumigel-llm-stack.py`. The installed command does not
depend on the checkout location. Rerun the installer to update the installed
runtime after updating the repository.

### Install logs

Each installer run writes a private log of its output and your `y/N` answers
to `install_logs/` in the checkout, with a copy in `/opt/litellm/install_logs/`.
Editor sessions are not logged. View a log with `less -R install_logs/<file>.log`.

### Installed files

The `install` command used below is a standard Linux file-copying tool, not a
package manager. `install -m 644` copies files with owner read/write and
everyone else read-only permissions. The launcher is then made executable
with `chmod +x`; its helper modules only need to be readable.

The interactive installer checks prerequisites, installs PyYAML, creates
The installer creates `/opt/litellm`, offers to copy the configuration examples,
and installs LiteLLM in `/opt/litellm/venv`:

- **LiteLLM:** pins **1.106.2**, the October incident advisory's recommended
  fallback. It downloads the platform-specific wheel from PyPI's file host,
  verifies its SHA-256 hash, bypasses pip's cache, and requires a successful
  `pip check`. It does not automatically track newer releases.
- **Prisma:** pins **0.15.0** and verifies its PyPI wheel SHA-256 from the
  shared `prisma_requirements` definition in [install.sh](install.sh). Pip
  resolves its transitive dependencies for the target environment.
- **PyYAML:** pins **6.0.3** and uses the shared `pyyaml_requirements`
  definition in [install.sh](install.sh), with
  `--require-hashes --only-binary=:all:`. The approved hashes cover all
  published non-yanked wheels. The installer downloads and verifies PyYAML
  into a private temporary directory before installing the verified wheel
  alongside LiteLLM. Missing compatible wheels or hash mismatches abort
  installation. Apt/dnf PyYAML remains managed by signed OS repositories and
  is not frozen to the pip version.
- **NVIDIA image:** the example digest covers Linux amd64/arm64, not arbitrary
  Unix kernels. GPU passthrough, compatible host drivers, and compatible Python
  dependencies are still required. A digest or hash pin does not make an
  otherwise incompatible platform supported.
- **Compromise protections:** compromised **1.107.0**, October startup-hook
  indicators, and historical March releases are blocked during installation,
  proxy startup, and batch reuse. See the
  [October incident response and exposure windows](security_incidents/litellm-oct-2026.md).

Add `export PATH="$HOME/.local/bin:$PATH"` to your shell profile if needed.

### LiteLLM version output and startup logs

The launcher and installer report the installed LiteLLM version:

- The launcher prints `LiteLLM version: <installed version>` on direct
  background and streamed starts, and on `litellm --start --dry-run`.
- Batch/group dry-runs print the version when previewing proxy recreation or
  reuse. For reuse, this is the installed package version, not verification of
  the running process's version.
- Version lookup reads package metadata after the filesystem security check; it
  does not execute `litellm --version` or import LiteLLM.
- The installer reports the installed version after verification.

Actual launches append a JSON `litellm_start_attempt` record to the proxy log
before execution. Each record contains `litellm_version`, `launcher_version`,
and a UTC `timestamp`; it records an attempt, not confirmed readiness.
Dry-runs do not execute the proxy or create a startup record, and reusing an
already-running proxy does not append one.
See [startup audit records](security_incidents/litellm-oct-2026.md#proxy-startup-audit-records)
for investigation limitations.

### Platform compatibility and installation failures

The pinned artifacts were validated on **Linux/glibc arm64 and amd64**.
A package can download successfully but still fail to install or run because
its Python ABI, CPU architecture, libc, or driver requirements do not match.
The LiteLLM selector also lists musl wheels, and the PyYAML lock includes other
platforms, but that does not establish that the complete stack works there.

On another distribution or Unix host, review and, where necessary, adjust:

- **PyYAML:** select wheels matching your Python version, architecture, and OS,
  and record their verified SHA-256 hashes in
  the `pyyaml_requirements` definition in [install.sh](install.sh). Prefer your
  distribution's signed PyYAML package for the launcher when available.
- **LiteLLM:** select a trusted, unaffected release and compatible wheel;
  update the version, platform selector, URLs, and hashes together in
  [hls_litellm_security.py](src/hls_litellm_security.py). Its current selector
  supports Linux glibc/musl arm64/amd64, not other Unix platforms.
- **NVIDIA vLLM image:** select a Linux image compatible with the Docker host's
  architecture, NVIDIA driver, and GPU runtime. Set its verified digest in
  `VLLM_DOCKER_IMAGE` in your installed `config/env`. A multi-platform digest
  supports only the platforms actually included in that image index.

These are not guarantees of macOS, BSD, or other Unix support: the GPU backends
require a compatible Linux Docker host with NVIDIA GPU passthrough. Some
platforms need a different deployment arrangement rather than different pins.
Read the original installation error first; network, permissions, dependency,
and hash-verification failures are not necessarily platform mismatches.
Never disable hash verification to get past an error, and never replace a hash
solely because the downloaded artifact did not match it.

Deployment files are separate from the checkout:

| Path | Purpose |
|---|---|
| `/opt/litellm/src` | Installed launcher and runtime helper modules |
| `/opt/litellm/config/env` | Paths, image, bind addresses, ports, keys |
| `/opt/litellm/config/config.yaml` | Models, aliases, groups, LiteLLM settings |
| `/opt/litellm/venv` | LiteLLM proxy virtual environment |
| `/opt/litellm/logs` | Timestamped proxy logs |
| `/opt/litellm/old_configs` | Timestamped configuration backups |

Missing or empty configuration files are initialized from the current examples.
Before replacing existing configuration files, the installer makes uniquely
named backups with owner-only permissions and reports their exact paths at the
end. On a fresh install, it reports that no previous configuration files needed
backing up. Legacy `config/.env`, root-level `env` / `.env`, and root-level
`config.yaml` are backed up rather than migrated as active configuration; the
originals remain in place. Review the backups and manually carry over any
host-specific values into the current examples.
With an existing virtual environment, the installer asks only whether to reuse
it or create a fresh one; the pinned LiteLLM version is installed either way.
A replaced environment is moved to `/opt/litellm/venv_backup_*/venv` and its
path is reported at the end. Declining both options aborts setup.

### Manual alternative

From your checkout root, on Debian/Ubuntu:

```bash
sudo apt install python3-yaml python3-venv
sudo mkdir -p /opt/litellm
sudo chown "$USER:$(id -gn)" /opt/litellm
mkdir -p /opt/litellm/config
# Fresh installation only: do not overwrite existing deployment settings.
cp config/env.example /opt/litellm/config/env
cp config/config.yaml.example /opt/litellm/config/config.yaml
python3 -m venv /opt/litellm/venv
/opt/litellm/venv/bin/pip install 'litellm[proxy]'
/opt/litellm/venv/bin/pip check
mkdir -p "$HOME/.local/bin"
mkdir -p /opt/litellm/src
install -m 644 src/harinezumigel-llm-stack.py src/hls_*.py /opt/litellm/src/
chmod +x /opt/litellm/src/harinezumigel-llm-stack.py
ln -s /opt/litellm/src/harinezumigel-llm-stack.py "$HOME/.local/bin/harinezumigel-llm-stack"
export PATH="$HOME/.local/bin:$PATH"
```

On Fedora/RHEL, PyYAML is available as `python3-pyyaml`; alternatively install
PyYAML in the Python environment used to run the launcher. The launcher and
LiteLLM proxy can use different Python environments.

## Configure the deployment

Start with [config/env.example](config/env.example) and
[config/config.yaml.example](config/config.yaml.example), copied to the paths
above. Review them before starting anything; the catalog includes alternative
models, not a recommendation to run them all.

- **`config.yaml` defines the models:** their names, aliases, groups, and runtime
  settings. See the [config.yaml guide](#configyaml-guide-models-groups-and-runtime-settings).
- **`env` defines deployment values:** URLs, ports, secrets, host paths, and
  Docker settings. See the [env guide](#env-guide-urls-ports-secrets-and-host-settings).
  Model entries reference these environment variables rather than embedding secrets.

### env guide: URLs, ports, secrets, and host settings

Edit `/opt/litellm/config/env`:

- Set `MODEL_ROOT` to the parent directory containing your model directories
  and `VLLM_MODEL_VOLUME` to mount
  that same directory at `/models` (example: `/opt/models:/models`).
  Set `VLLM_CACHE_VOLUME` to a persistent host cache.
- Check `LITELLM_BIN` and `LITELLM_VENV_ACTIVATE` point to your proxy environment.
- Choose a `VLLM_DOCKER_IMAGE` compatible with your host; check `nvidia-smi`
  and the image's requirements rather than assuming the example tag fits.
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

**Bind address and routing address serve different purposes:**

- `VLLM_BIND_HOST` selects the host interface on which Docker publishes backend
  ports. `VLLM_HOST` supplies the address LiteLLM connects to through the
  `*_API_BASE` URLs.
- If only the host-based LiteLLM proxy needs backend access, prefer
  `VLLM_BIND_HOST=127.0.0.1` and `VLLM_HOST=127.0.0.1`. Clients can access the
  proxy without direct network access to the backends.
- If direct backend access is needed on a specific network interface, use that
  interface's host IP for both values, for example:

  ```bash
  VLLM_BIND_HOST=192.168.100.50
  VLLM_HOST=192.168.100.50
  ```

  This limits the bind to that address, rather than all interfaces, but still
  permits network access through it subject to firewall rules and authentication.
  Do not leave `VLLM_HOST=localhost` with this restricted bind: loopback is a
  different address, so LiteLLM cannot reach the published backend port there.
- `VLLM_BIND_HOST=0.0.0.0` listens on all IPv4 interfaces, including loopback;
  it is not needed for the same-host setup above. Restrict the bind to the
  interface actually needed instead of exposing every interface.

Changing `VLLM_BIND_HOST` requires recreating affected backend containers.
Changing `LITELLM_BIND_HOST`, `VLLM_HOST`, or the backend URLs requires restarting
LiteLLM. Existing containers retain their original bind until recreated.
If your backends already bind to `127.0.0.1` and only `VLLM_HOST` was wrong,
correct it and restart only LiteLLM; no backend recreation is needed:

```bash
harinezumigel-llm-stack litellm --stop &&
  harinezumigel-llm-stack litellm --start
```

Each backend needs a distinct port and a matching `*_API_BASE`. The example uses
8003 for Guard, 8013 for the 14B inference model, 8018 for the 7B judge, and
8005 for `coder`; LiteLLM uses 4000.
The RAG embedding/reranking backends use 8014/8015 for BGE and 8016/8017 for
Snowflake/mMARCO. These private backend ports do not need inbound LAN access.
The launcher expands env references. Whitespace-separated inline comments are
supported; quote values containing a literal whitespace-separated `#`.

Every model needs an explicit `model_info.model_dir`, matching a directory
under `MODEL_ROOT`, for example:

```text
/opt/models/
├── mistral-7b-instruct-v0.3/
├── llama-guard3-8b/
├── Qwen2.5-14B-Instruct/
├── Qwen2.5-7B-Instruct/
├── Qwen3-Coder-Next-AWQ/
├── bge-m3/
├── bge-reranker-v2-m3/
├── snowflake-arctic-embed-l-v2.0/
└── mmarco-mMiniLMv2-L12-H384-v1/
```

Download each model's weights, tokenizer, and configuration files from its
upstream repository into the matching directory under `/opt/models` (the
example `MODEL_ROOT`).

> ❗ **Important**
> Complete any upstream access or license acceptance requirements before downloading.

If you choose a different root, update both
`MODEL_ROOT` and `VLLM_MODEL_VOLUME` to match.

For example, download Mistral into the directory used by its supplied entry:

```bash
hf download mistralai/Mistral-7B-Instruct-v0.3 \
  --local-dir /opt/models/mistral-7b-instruct-v0.3
```

> ❗ **Important**
> The launcher does not download model files. Missing model directories block
> startup. Keep model files and other persistent data on mounted host storage, never
> only inside containers.

Use `--local-dir` to download into the configured model directory. Without it,
`hf download` normally stores files in the Hugging Face cache instead.


The deployment base is currently fixed as `/opt/litellm` in the launcher and
must exist even for help/list operations. Deployment settings are read from
`/opt/litellm/config/env`, model configuration from
`/opt/litellm/config/config.yaml`, and logs are stored in `/opt/litellm/logs`.
`LITELLM_CONFIG` is not used.

### config.yaml guide: models, groups, and runtime settings

Use `/opt/litellm/config/config.yaml` to define model entries, reusable groups,
and proxy settings. The following sections explain these parts together.

#### The alternative Mistral entry

This shortened example illustrates the supplied Mistral 7B profile and its
`inference_old` CLI alias; it is an alternative to the `inference` model in the
`rag` group. This example is for reference: **do not replace or edit the
existing `mistral_7b` entry for this walkthrough**, and do not add a duplicate
model or a second `model_list` key. The Guard, judge, and coder entries also
remain as supplied.

```yaml
model_list:
  - model_name: mistral_7b
    litellm_params:
      litellm_provider: openai
      model: openai/mistral_7b
      api_base: os.environ/MISTRAL_7B_API_BASE
      api_key: os.environ/LOCAL_VLLM_API_KEY
      request_timeout: 600
      num_retries: 0
    rebuild: true
    model_info:
      mode: inference
      alias: inference_old
      model_dir: mistral-7b-instruct-v0.3
      generation_config: vllm
      override_generation_config:
        temperature: 0.7
        top_p: 0.9
      context_length: 32768
      max_input_tokens: 28000
      max_output_tokens: 2048
      max_tokens: 2048
      gpu_memory_utilization: 0.27
      enforce_eager: false
      ipc: host
      dtype: auto
      max_num_seqs: 1
      max_num_batched_tokens: 4096
      speculative_config:
        method: ngram
        num_speculative_tokens: 5
        prompt_lookup_max: 4
        prompt_lookup_min: 2
      enable_prefix_caching: true
      description: "Fast general assistant, summaries, command-line help."
      detail: "Mistral 7B v0.3 fast lightweight fallback model with 32K context"
      license: "See upstream model license"
      upstream: "https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3"
```

These are hardware-dependent starting values, not universal sizing rules.
The supplied `rag` group budgets 0.35 for inference, 0.16 for Guard, 0.20 for
the judge, and 0.08 each for embeddings and reranking (0.87 total).
`rag_old` totals 0.79 with Mistral at 0.27; `coder` uses 0.90. Fractions are
GPU memory budgets, not compute limits.
Weights, KV cache, context size, concurrency, and unified-memory behavior all
affect whether the models actually fit.

Keep proxy authentication configured at the YAML top level:

```yaml
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
```

**Names matter:** `model_info.alias` is a case-sensitive CLI shortcut and must
be unique. It does not rename an API model. With this entry, vLLM serves
`mistral_7b`, LiteLLM routes `openai/mistral_7b`, and API clients request
`"model": "mistral_7b"` regardless of which CLI name started it.

#### Define reusable groups

Replace the top-level `model_groups` mapping in your installed YAML with this
mapping, alongside `model_list`. The supplied example already has `rag` and
`rag_old`; **add `coding` before using the switching commands**:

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
  coding:
    - coder
    - litellm
```

Members are configured model names, aliases, or LiteLLM targets. Nested groups
and `all` are not allowed. Selection is ordered, with duplicates removed in
first-seen order. Positional models and `--group` cannot be combined.
Putting LiteLLM last starts it after backend readiness; stop operations also
follow the declared order.

#### Additional configuration keys

All model entries require `context_length`, `max_input_tokens`,
`max_output_tokens`, and `gpu_memory_utilization` under `model_info`, plus
`model_dir` for startup. `rebuild: true` belongs at the **model entry level**,
not inside `model_info`, and permits explicit recreation.

| Optional `model_info` fields | Purpose |
|---|---|
| `mode` | Launcher classification for startup summaries and log hints (`inference`, `embedding`, or `rerank`) |
| `alias`, `description`, `detail`, `license`, `upstream` | CLI naming and model metadata |
| `dtype`, `quantization`, `kv_cache_dtype` | Weight / cache precision; match the model and image |
| `max_tokens` | Optional LiteLLM model token-limit metadata |
| `max_num_seqs`, `max_num_batched_tokens` | Concurrency and batching |
| `ipc`, `enforce_eager`, `trust_remote_code`, `enable_prefix_caching`, `enable_chunked_prefill` | Docker IPC and vLLM execution settings; only enable remote code for trusted models |
| `generation_config` | Generation config source; defaults to `vllm`, avoiding inherited model defaults |
| `override_generation_config` | Backend generation defaults, forwarded as JSON to vLLM |
| `attention_backend`, `attention_config` | Attention implementation settings |
| `compilation_config`, `structured_outputs_config`, `speculative_config` | Version-dependent vLLM config objects or JSON strings |
| `enable_auto_tool_choice`, `tool_call_parser`, `reasoning_parser`, `reasoning_config` | Tool calling and reasoning parsing |

Config objects are serialized to JSON for vLLM. Check the selected image's
schema: the launcher does not validate every forwarded setting, and values
such as `compilation_config.mode: max-autotune` are not supported everywhere.
A parser nested in `reasoning_config` is moved to `--reasoning-parser`;
conflicting parsers and legacy `enable_reasoning` / `enable_thinking` keys
there are rejected.

The example config enables n-gram speculative decoding for LLMs without a
model-specific speculative setup (five draft tokens, prompt lookup lengths 2–4).
Embedding and reranking models do not use speculative decoding; existing MTP
and DFlash profiles are preserved. `model_info.speculative_config` is forwarded
as JSON to `--speculative-config`. Set it to `null` to disable forwarding.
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
under the model's `model_info` in `/opt/litellm/config/config.yaml`, alongside
`override_generation_config`, as shown above. `auto` and `vllm` are literal
values defined by vLLM, not names of models or groups. The launcher passes
this setting as `--generation-config`; if omitted, the launcher explicitly
passes `vllm` (rather than using vLLM's own `auto` default).
It determines the starting point:

- `auto` (explicit opt-in): load the model's generation configuration, then replace
  the specified values with those in `override_generation_config`.
- `vllm` (the launcher default): skip the model's generation configuration and
  apply your overrides to vLLM's built-in defaults.

Use generation-config keys supported by the vLLM version in your container
image. The launcher forwards the mapping rather than filtering unsupported
keys. To apply changed defaults to an existing container, use
`--start --recreate` (requires `rebuild: true`).

Keep deployment sampling defaults in `model_info.override_generation_config`,
not duplicated in `litellm_params`. The launcher rejects a parameter defined in
both locations, even when the values are identical. Existing proxy-only defaults
in `litellm_params` remain supported and are handled by LiteLLM. The sampling
summary labels the two sources as `backend default` and `proxy default`;
these are configured defaults, not necessarily the values used by each request.

Explicit request sampling values take precedence over backend sampling defaults.
For example, a VS Code client sending `temperature: 0.2` overrides a backend
default of `0.7`, provided the client sends it and LiteLLM forwards it.
Server-wide limits still apply; for example,
`max_new_tokens` in the generation configuration can cap output length.

**Migrating an existing configuration:** move sampling defaults such as
`temperature`, `top_p`, and penalties from `litellm_params` into
`model_info.override_generation_config`, resolving conflicting values explicitly.
Keep routing, authentication, and proxy settings in `litellm_params`. Set
`generation_config: auto` explicitly if you want to retain inherited model
generation defaults; otherwise the launcher now uses `vllm`. Recreate backend
containers to apply the new startup settings, and restart LiteLLM after changing
its configuration.

## Run and switch workloads

After installing, downloading model files, and configuring the groups above:

```bash
harinezumigel-llm-stack --list                 # aliases and groups
harinezumigel-llm-stack                        # detailed model settings
# Preview container creation without launching model backends.
harinezumigel-llm-stack --group rag --start --dry-run
# Create and start missing backend containers; reuse any existing ones.
harinezumigel-llm-stack --group rag --start
harinezumigel-llm-stack --group rag --ps
```

No separate `docker create` command is needed: `--start` creates missing vLLM
containers from the configured image, mounts the model files, and starts them.
LiteLLM is launched separately as a host process. To explicitly replace existing
backend containers after changing their configuration, preview and then recreate:

```bash
harinezumigel-llm-stack --group rag --start --recreate --dry-run
harinezumigel-llm-stack --group rag --start --recreate
```

Recreation requires `rebuild: true` on each selected vLLM entry and removes
container-local data; mounted model files remain on the host.

Before switching, stop client traffic. Stop the old group **successfully**
before starting the new one:

```bash
# RAG -> coding (also stops/restarts the shared proxy)
harinezumigel-llm-stack --group rag --stop &&
  harinezumigel-llm-stack --group coding --start

# Coding -> RAG
harinezumigel-llm-stack --group coding --stop &&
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
- Batch startup validates selected names, directories, runtime settings, ports,
  and recreation permissions before launching any selected vLLM container.
  It starts targets sequentially and waits for each backend's HTTP `/health`
  to return 200. Docker's `running` state alone is not readiness.
- Already healthy reused backends do not replay old logs. LiteLLM starts
  detached, without the vLLM readiness monitor.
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
- Failure or timeout stops the sequence with a nonzero exit and diagnostics.
  Earlier starts remain running; later targets are not attempted. Ctrl+C
  stops monitoring/further starts and leaves backends running (exit 130).
- Backend ports and vLLM runtime settings are configured in `config.yaml`;
  the CLI does not override them. Request-level sampling parameters remain
  available to API clients.
- Ordinary starts reuse running containers or start stopped containers with
  their **original Docker arguments**. To apply changed image, mount, context,
  or other startup settings, use `--start --recreate`. Every selected vLLM
  entry must permit this via top-level `rebuild: true`.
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
- If missing locally, Docker pulls the vLLM server image specified by
  `VLLM_DOCKER_IMAGE` in `/opt/litellm/config/env`
  (the digest-pinned `nvcr.io/nvidia/vllm:26.05.post1-py3` release in the example).
  This is the container image, not the model files; an existing local image is
  not updated by this check.
- Confirmed driver-version mismatches abort startup and dry runs; other
  compatibility-probe errors are warnings.
- Available memory must cover the configured GPU 0 memory budget; batch planning
  can also check the combined budget for new starts. Insufficient memory or
  unreadable memory data abort both startup and dry-run.
- On NVIDIA GB10, unavailable GPU memory counters use `/proc/meminfo`
  `MemAvailable` and `MemTotal` instead, matching DGX Dashboard's shared system
  memory counters. Output explicitly identifies shared system memory; CPU and
  GPU workloads compete for this pool. Other GPUs do not use this fallback.
- These checks do not guarantee successful loading.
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
| Read-only status of all configured models and LiteLLM | `harinezumigel-llm-stack --status` |
| Container status for configured models | `harinezumigel-llm-stack all --ps` |
| Recent grouped log snapshots | `harinezumigel-llm-stack --group rag --show-log --tail 50` |
| Follow one backend | `harinezumigel-llm-stack inference_old --stream-log` |
| Follow proxy logs | `harinezumigel-llm-stack litellm --show-log --follow` |
| Locate Docker and proxy logs | `harinezumigel-llm-stack all --show-log-path` |
| Clean proxy log files | `harinezumigel-llm-stack litellm --clean-log` |

`--help` and missing-action errors list every CLI option directly from the
argument parser, including log paths, cleanup, status, and startup modifiers.

Use `--status` alone to list every configured model, including models without
containers, and the LiteLLM proxy's running/stopped state and PIDs for this
configuration. Matching containers include `docker ps -a` details: name, state,
readiness, ID, image, uptime/exit status, creation date/time in compact UTC
format, and published ports.
Not-started models appear first; running or restarting models appear last,
followed by LiteLLM. Unrelated containers are excluded.

For running vLLM containers, readiness means an application startup-complete
message was found in Docker logs since the container's latest start. For
LiteLLM, the check matches timestamped JSON Uvicorn startup messages to the
current proxy PID. If the current log cannot be matched (for example, logging
is not in JSON format or logs were removed), readiness is `unknown`. A running
service without a startup-complete message is `starting` when its startup log
can be identified. Ready rows are green; starting and unknown rows are turquoise
on supported terminals, respecting `NO_COLOR` and the existing color settings.

The command only reads status and logs; it does not start, stop, or modify
services. Log readiness indicates startup completed, not current API health.
Docker status query failures are errors; inaccessible readiness logs produce a
warning and `unknown` readiness.

### Check all configured models

Use the model checker to make sequential API smoke tests through the local
LiteLLM proxy:

```bash
# Preview eligible model checks without starting containers or making requests.
python src/test_configured_models.py --preview

# Test every configured model.
python src/test_configured_models.py

# Test selected models by configured name or alias.
python src/test_configured_models.py --models guard bge-m3-embedder
```

The checker requires `LITELLM_MASTER_KEY` for actual tests. It stops LiteLLM and
all configured model backends before testing, starts the proxy and each selected
model in turn, and stops them when finished. Use `--startup-timeout SECONDS` to
set the startup deadline (default 1800) or `--max-tokens COUNT` to change the
maximum generated tokens (default 1024).

Add `--recreate` to rebuild each selected model before testing; the checker
prompts for confirmation. Recreation deletes container-local data. The warning
is shown in red on terminals that support color.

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

Proxy logs are timestamped under `/opt/litellm/logs`; this directory is created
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
  stopped, removed, or recreated.
- **LiteLLM:** remove managed `.log` files under `/opt/litellm/logs`, without
  following symlinks. If the directory exists but contains no managed log files,
  cleanup reports `Status: ✓ Cleaned`. A missing directory is left absent and
  reported as skipped.
- **Groups:** clean only the selected members' logs. Proxy logs are included
  only if `litellm` is a member of the group.
- **`all`:** clean configured vLLM backend logs and LiteLLM proxy logs.

Cleanup deletes diagnostic history, not model weights or configuration. Services
are not restarted; running backends can immediately write new log entries.
Preview with `--dry-run` and save any logs you need before cleaning.

### Call the proxy

With the `rag` group running, use the target host's LAN IP from the example above
(replace it if yours differs) and replace the placeholder with your proxy master key:

```bash
curl http://192.168.100.50:4000/v1/chat/completions \
  -H 'Authorization: Bearer YOUR_LITELLM_MASTER_KEY' \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2_5_14b_instruct","messages":[{"role":"user","content":"Explain retrieval-augmented generation briefly."}],"max_tokens":128}'
```

This calls the Qwen2.5-14B inference model directly through the proxy, not the
complete RAG workflow.

## Troubleshooting and safety

| Symptom | Check / action |
|---|---|
| CLI fails before showing help | Ensure `/opt/litellm`, `config/env`, and required env settings exist; use the installer. |
| Command or imports not found | Check `~/.local/bin` is on `PATH` and its symlink points to `/opt/litellm/src/harinezumigel-llm-stack.py`, with the `hls_*.py` helpers alongside it. |
| Model directory missing | Match `model_info.model_dir` exactly to a model directory under `MODEL_ROOT`; verify the `/models` mount. |
| Backend/proxy port occupied | Inspect `ss -ltn` and container/process status. Fix conflicting ports/URLs; do not assume another service is reusable. |
| Driver compatibility failure | Compare `nvidia-smi` with `VLLM_DOCKER_IMAGE` requirements. Choose a compatible image or upgrade the driver, then explicitly recreate affected containers. |
| Insufficient VRAM / OOM | Stop the other workload first. Reduce context, concurrency, or memory budget only as appropriate; too small a budget cannot hold the weights/cache. Recreate to apply changes. |
| Request authentication failure | Use `LITELLM_MASTER_KEY` for clients; verify `litellm_params.api_key` references `LOCAL_VLLM_API_KEY` for backends. Recreate/restart affected services after key changes. |
| API model not found / invalid model | Use YAML `model_name` or a configured `router_settings.model_group_alias`, not a CLI-only alias. For BGE embeddings use `bge-m3-embedder` (or `bge-m3`), not `BAAI/bge-m3`. Keep `litellm_params.model` consistent with the backend's served name. |
| Configuration changes ignored | Stop/start only LiteLLM for proxy routing or API-alias changes. Recreate affected vLLM containers only when their startup settings change. |
| Reused proxy venv has conflicts | Run `/opt/litellm/venv/bin/pip check`; rerun the installer and choose reinstallation if needed. |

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

Set `HLS_SUCCESS_COLOR`, `HLS_FAILURE_COLOR`, `HLS_WARNING_COLOR`,
`HLS_ACCENT_COLOR`, and `HLS_HEADING_COLOR` in the deployment env. Defaults are
`green`, `red`, `yellow`, `cyan`, and `default`. Accepted colors are the eight
standard terminal names, their `bright-` variants, and `default`. For
low-contrast palettes, use `NO_COLOR=1`.

## Development and project information

The launcher entry point and lifecycle logic live in
`src/harinezumigel-llm-stack.py`; `hls_selection.py`, `hls_startup.py`,
`hls_preflight.py`, and `hls_terminal.py` separate selection, monitoring,
GPU/image checks, and terminal presentation.

From your existing checkout root:

```bash
python3 -m venv .venv
.venv/bin/pip install pyyaml pytest
.venv/bin/python -m pytest tests/ -q
```

Tests mock Docker/GPU operations; startup tests also use local subprocesses to
verify readiness and log-follower cleanup. Their bootstrap uses
`config/env.example`, without requiring an installed deployment. Standard
library discovery also works: `.venv/bin/python -m unittest discover -s tests`.
The development `.venv` is separate from the proxy's `/opt/litellm/venv`.

For local development, `python3 src/fix_settings.py` applies its site-specific
env settings (with a private backup) and switches the user command symlink to
the launcher in that repository's `src/` directory. Review its settings before
running it; this helper is not part of the installed runtime. In this mode,
keep the checkout in place. Rerunning `./install.sh` restores the normal link
to `/opt/litellm/src/harinezumigel-llm-stack.py`.

See [CONTRIBUTING.md](CONTRIBUTING.md) for contributions,
[CHANGELOG.md](CHANGELOG.md) for changes, and
[GitHub issues](https://github.com/Harinezumigel/harinezumigel-llm-stack/issues)
for problems or questions.

### License and upstream projects

This repository is [MIT licensed](LICENSE). Referenced model weights have
their **own upstream licenses, access conditions, and usage restrictions**;
the repository license does not grant rights to those weights.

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
