# Install

## Requirements

- Python 3.10+ and Linux glibc/musl on arm64 or amd64 for the pinned LiteLLM
  wheel.
- Docker, NVIDIA Container Toolkit, and a compatible NVIDIA GPU and driver.
- Downloaded model files; the launcher does not download models.

## Install

From the repository root, run the combined installer and configuration wizard
as your normal user:

```bash
python3 setup.py
```

This single command prepares `/opt/litellm`, installs the launcher and
dependencies, initializes configuration, and runs the interactive wizard.
There is no separate `install.sh` or configuration command required for the
initial installation. The installer may prompt for your sudo password in the
terminal when creating the installation directory or installing system packages.

The installer installs hash-verified LiteLLM **1.108.28 LTS**, Prisma
**0.15.0**, and pip-installed PyYAML **6.0.3**, and creates the launcher
symlink under `~/.local/bin`. Before installation it verifies that
`LITELLM_VENV_ACTIVATE` and `LITELLM_BIN` in `config/env.example` match
`INSTALL_DIR` in `setup.py`; mismatches abort before installation changes.
The launcher resolves its own path (including the command symlink) to locate
the installation, then loads `config/env` there into its process environment.
`INSTALL_ROOT` must be nonempty and resolve to that same installation directory;
a missing value or mismatch is an error, not a redirect to another installation.
No shell export is required. The model configuration is `config/config.yaml`
under that installation.
Add `export PATH="$HOME/.local/bin:$PATH"` to
your shell profile if the command is not found. The setup wizard asks about
deployment settings and suggests defaults. At the end, you can separately open
each configuration file in `$EDITOR` (or `nano`); editor sessions are not logged
and may expose secrets on screen.

## Configure the deployment

The wizard runs automatically during installation and updates
`/opt/litellm/config/`, not the checkout's examples. Manually entered API keys
are masked with `*` on a terminal. To change settings later without reinstalling,
rerun just the wizard on an existing current installation:

```bash
/opt/litellm/venv/bin/python /opt/litellm/src/setup.py --configure-only
```

It suggests existing settings that you can accept or override, lets you keep or
enter your own API keys (regenerating the master key means updating every
caller), and reports per-model settings declared in
`model_info.required_settings`, such as Qwen4 remote code. Qwen4 requires this
opt-in to run. Set `model_info.trust_remote_code` explicitly in `config.yaml`
after reviewing the model code and assessing the risks, or use setup's per-model
choice: keep current (default), enable, or disable. Starts never prompt and stop
if the declared requirement is not met.
These declarations are not an exhaustive safety audit. Changed files
are backed up in `/opt/litellm/old_configs`; existing containers must be
recreated to apply backend key or remote-code changes.

Review and complete deployment-specific changes as needed:

```bash
nano /opt/litellm/config/env
nano /opt/litellm/config/config.yaml
```

- `env` — Set `MODEL_ROOT`, choose a `VLLM_DOCKER_IMAGE` compatible with your
  NVIDIA driver, and set `LITELLM_BIND_HOST` to `127.0.0.1` or your trusted
  LAN IP. For local vLLM backends, keep `VLLM_HOST` and `VLLM_BIND_HOST` at
  `127.0.0.1` to keep backend ports private. See the [network architecture and
  security isolation guidance](SECURITY.md#network-architecture--security-isolation).
- **Before starting services, replace both `sk-change-me` placeholders with
  strong, randomly generated secrets.** The wizard allows blank or matching
  keys but warns about them; blank keys may disable authentication or prevent
  access. Separate secrets are recommended. `LITELLM_MASTER_KEY` authenticates
  clients to LiteLLM; `LOCAL_VLLM_API_KEY` authenticates LiteLLM to the vLLM
  backends and must match the key configured in their containers. The example
  values are public placeholders, not safe defaults; do not commit or share
  your real keys.
- `config.yaml` — Keep or edit model entries to match the model directories in
  `MODEL_ROOT` and the API-base variables in `env`; adjust `model_groups` and
  aliases for the workloads you want. This tells the launcher what to start
  and LiteLLM where to route requests.

The installer initializes missing files from `config/env.example` and
`config/config.yaml.example`. If you choose to replace existing files with the
examples, the originals are backed up in `/opt/litellm/old_configs`. Review
the configuration before starting services; see the [README configuration
guide](README.md#configure-the-deployment).

## Quick try: supplied `rag` group

Download complete model files into subdirectories of `MODEL_ROOT` matching the
`model_dir` values in `config.yaml`: `Qwen2.5-14B-Instruct`,
`llama-guard3-8b`, `Qwen2.5-7B-Instruct`, `bge-m3`, and
`bge-reranker-v2-m3`. Pull the driver-compatible image selected by
`VLLM_DOCKER_IMAGE`; the launcher does not download models or images.

Preview, then start the supplied group:

```bash
harinezumigel-llm-stack --group rag --start --dry-run
harinezumigel-llm-stack --group rag --start
```

The alternative `rag_old` group requires its own configured model files.

## Reinstall or update

Rerun `python3 setup.py` after updating the repository. If the installation
directory exists, setup explains what will be kept and requires typing `DELETE`
to proceed. It backs up current and legacy configuration files in `old_configs/`,
then removes everything except `logs/`, `install_logs/`, and `old_configs/`.
Existing configuration backups are retained. Configuration is initialized from
the updated checkout examples, not restored automatically from backups.
If a backup fails, deletion does not proceed. Declining `DELETE` cancels setup
without changing the installation.
Mounted paths and symlinked installation directories are refused.
A missing or outdated `.hls-install-format` requires a fresh install;
`--configure-only` also refuses such installations. The marker is written after
the virtual environment is installed, before the configuration wizard.
Run the new checkout's `setup.py` when updating: older installed copies cannot
enforce a guard they do not contain. Every install creates a new virtual
environment without a separate reuse/recreate prompt. Dependencies use the
updated checkout's reviewed, hash-pinned versions, not an unreviewed latest
release from the package registry.
The installation directory must be an absolute path with at least two
components; setup and the launcher reject paths such as `/` and `/opt`.

Installer logs are written to `install_logs/` in the checkout and copied to
`/opt/litellm/install_logs/` when possible. Setup writes a private
`setup_*.log` under `/opt/litellm/logs/`; answers and secrets are not logged.
LiteLLM proxy logs are also under `/opt/litellm/logs/`.
