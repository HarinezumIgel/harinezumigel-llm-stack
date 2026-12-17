# Install

## Quick start

1. Check the [requirements](#requirements).
2. From the repository root, run as your normal user and complete the wizard:
   ```bash
   python3 setup.py
   ```
   Accept `/opt/hls_llm_stack` at the installation-root prompt or enter another
   absolute path ending in `hls_llm_stack`, at least two directories below `/`.
   **Existing installation?** Stop services first. Typing `DELETE` authorizes
   a fresh install; configuration is backed up and logs are retained. Version 1
   and TCP/native configurations are not migrated. See
   [reinstall or update](#reinstall-or-update).
3. **Before starting, manually download the configured Docker image(s) and
   the complete LLM checkpoint.** `VLLM_DOCKER_IMAGE` is the shared base image;
   Qwen4 uses its `model_info.docker_image` override instead. Setup reports image
   availability; `harinezumigel-llm-stack --check-config` reports missing images
   with pull guidance. Start/dry-run checks report missing model directories.
   Review and accept the upstream license terms and any required access
   agreement before downloading. Nothing is downloaded automatically. Use the explicit
   [Qwen4 download commands](#example-qwen4) below.
4. Review the installed configuration and replace placeholder keys. For Qwen4,
   review the checkpoint code and dependencies before enabling
   `model_info.trust_remote_code`; the supplied checkpoint requires it.
5. Preview, then start Qwen4 using its `coder` alias:
   ```bash
   harinezumigel-llm-stack coder --start --dry-run
   harinezumigel-llm-stack coder --start
   ```

Use the installed command, not the checkout's launcher. No shell export of
`INSTALL_ROOT` is needed. Detailed instructions follow.

## Requirements

- Python 3.10+ and PyYAML.
- Docker, NVIDIA Container Toolkit, and a compatible NVIDIA GPU and driver.
- The configured Docker image(s) and complete model files must already be
  downloaded before starting, including a start dry-run. The scripts indicate
  missing items; they do not download images or models automatically.

## Installation details

### Choose the installation directory

Choose the installation root in `setup.py` before installation begins.
The prompt suggests `INSTALL_ROOT` from the checkout's `config/env.example`,
which defaults to `/opt/hls_llm_stack`. Press Enter to accept it or enter your
own path; no example-file edit or shell export is required.

```dotenv
INSTALL_ROOT=/opt/hls_llm_stack
```

Use an absolute path ending in `hls_llm_stack`, with at least two components below
`/`, such as `/opt/hls_llm_stack` or `/srv/services/hls_llm_stack`. Relative paths, `..`,
shallow paths such as `/` and `/opt`, and a different final directory name are
rejected. Use a real directory, not a symlink.
The derived per-model Unix socket path must fit Linux's 107-byte pathname
limit, and the installation path cannot contain a comma because Docker uses
it in a bind mount. Choose a short installation root.
The installer validates the suggested root, then
checks your selection before creating installation logs or changing files.
It checks again before deletion, retaining the existing mount, symlink,
backup, and `DELETE` safeguards. The installed environment records the chosen
`INSTALL_ROOT`; the checkout's examples are unchanged.

The previous `/opt/litellm` installation is not moved or deleted automatically.
Stop its services before installing at the new root. Review and transfer any
needed settings manually; command symlinks are retargeted to the new installation.
The command names are `harinezumigel-llm-stack` and `test_configured_models`.

All `/opt/hls_llm_stack` paths below assume the default; substitute your chosen root
if you change it. `MODEL_ROOT` is separate and controls where model files live.
Its default is `/opt/models`. It must be absolute and must not resolve to `/`.
The installation root's depth and final-name restrictions do not apply.

### Run setup

From the repository root, run the combined installer and configuration wizard
as your normal user:

```bash
python3 setup.py
```

This single command prepares `INSTALL_ROOT`, installs the launcher and
dependencies, initializes configuration, and runs the interactive wizard.
There is no separate `install.sh` or configuration command required for the
initial installation. The installer may prompt for your sudo password in the
terminal when creating the installation directory or installing system packages.

If the Docker prerequisite check fails, run `docker info` as the same user to
see whether the daemon is stopped or access is denied. Docker group membership
grants root-equivalent privileges; do not run the installer as root.
Startup and LiteLLM stop require a working systemd user manager to verify and
stop any recognized legacy listener safely.

The installer does not install native LiteLLM or Prisma. It installs PyYAML
if needed, using the system package manager or a hash-verified pip requirement.
It creates two command symlinks under `~/.local/bin`:

- `harinezumigel-llm-stack` → `INSTALL_ROOT/src/harinezumigel-llm-stack.py`
- `test_configured_models` → `INSTALL_ROOT/src/test_configured_models.py`

Both point to installed scripts, not the checkout. Existing symlinks are
replaced; replacing a regular file requires confirmation. Failure to create
a link aborts installation with an error.

Add `export PATH="$HOME/.local/bin:$PATH"` to your shell profile if the command
is not found. The setup wizard asks about deployment settings and suggests
defaults. At the end, you can separately open
each configuration file in `$EDITOR` (or `nano`); editor sessions are not logged
and may expose secrets on screen. Setup does not start the services.

### How the launcher finds configuration

Run the installed `harinezumigel-llm-stack` command, not the launcher inside
the checkout. It works independently of your current working directory:

1. Resolve the launcher path, following the command symlink, to locate the
   installation root above `src/`.
2. Load that installation's `config/env` into the launcher's process
   environment. File values override inherited variables.
3. Require a nonempty `INSTALL_ROOT`, validate its path, and check that it
   resolves to the located installation root. A mismatch is an error, not a
   redirect to another installation.
4. Use `config/config.yaml` under that same installation for model settings.

No shell export or sourcing of `config/env` is needed. Merely changing
`INSTALL_ROOT` in the installed environment file does not move an installation.

## Configure the deployment

For configuration details, see
[Configure the deployment in the README](README.md#configure-the-deployment).

The wizard runs automatically during installation and updates
`/opt/hls_llm_stack/config/`, not the checkout's examples. Manually entered API keys
are masked with `*` on a terminal. The installer remains in the checkout; it
is not copied into the installation. To change settings later without
reinstalling, run just the wizard from the repository root:

```bash
python3 ./setup.py --configure-only \
  --install-root /opt/hls_llm_stack
```

Substitute your installation root. During installation, setup
passes the selected root to the checkout's wizard automatically.
Without `--install-root`, reconfiguration uses `INSTALL_ROOT` from the
checkout's `config/env.example` to locate the installation. Suggested values
come from the installed configuration, not the checkout's examples.
This does not reinstall dependencies or relocate the installation.
Before logging or prompting, setup validates the stored `INSTALL_ROOT`.
It must resolve to the located installation root.
`MODEL_ROOT` must be absolute, must not contain `:`, and must not resolve to `/`.
Invalid values stop setup with an error.
Enter a valid Caddy bind IP explicitly, even when reconfiguring. Choose HTTPS,
HTTP, or both and override either listener port if needed. The wizard displays
both URLs and identifies which are enabled. HTTP sends credentials and requests
in plaintext; restrict access to trusted networks.
The wizard rejects native or backend TCP configuration. Newly initialized
configuration files are private (mode `0600`).
It suggests existing settings that you can accept or override, lets you keep or
enter your own API keys (regenerating the master key means updating every
caller), and reports per-model settings declared in
`model_info.required_settings`, such as Qwen4 remote code. Qwen4 requires this
opt-in to run. Set `model_info.trust_remote_code` explicitly in `config.yaml`
after reviewing the model code and assessing the risks, or use setup's per-model
choice: `1` = keep current (default), `2` = enable, `3` = disable.
Starts never prompt and stop if the declared requirement is not met.
These declarations are not an exhaustive safety audit. Changed files
are backed up in `/opt/hls_llm_stack/old_configs`; existing containers must be
recreated to apply backend key or remote-code changes.

If an error persists, run `python3 setup.py` from a checkout.
Reinstalling replaces installation contents after confirmation.
Configuration backups are retained.
If the error persists after reinstalling, use a fresh checkout:

```bash
git clone https://github.com/HarinezumIgel/harinezumigel-llm-stack.git "$HOME/hls-llm-stack-fresh"
cd "$HOME/hls-llm-stack-fresh" && python3 setup.py
```

`VLLM_DOCKER_IMAGE` is the shared image for models without a
`model_info.docker_image` override. The wizard reports local availability for
the suggested/selected shared image and per-model overrides.
Model-specific guidance also shows the host model
directory; this is not a Docker pull destination. If Docker cannot be queried,
setup reports that availability could not be checked. It does not pull images
or download model files.

Review and complete deployment-specific changes as needed:

```bash
nano /opt/hls_llm_stack/config/env
nano /opt/hls_llm_stack/config/config.yaml
```

- `env` — Keep `INSTALL_ROOT` consistent with the installed location. Set
  `MODEL_ROOT`, choose reviewed `CADDY_DOCKER_IMAGE`, `LITELLM_DOCKER_IMAGE` and
  `VLLM_DOCKER_IMAGE` values compatible with your
  NVIDIA driver, and set `CADDY_BIND_HOST` to `127.0.0.1` or your trusted
  LAN IP. vLLM backends use Unix sockets rather than published ports.
  Caddy uses host networking; restrict and verify firewall access. See the [network architecture and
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
  `MODEL_ROOT`; adjust `model_groups` and aliases for the workloads you want.
  The launcher derives each backend socket from its `model_name`.

Fresh installation and reinstallation initialize configuration from
`config/env.example` and `config/config.yaml.example`. The configuration-only
wizard edits the installed files and backs up each changed file in
`/opt/hls_llm_stack/old_configs`; it does not import new groups from the example.
Add any missing groups, such as `code_assistence`, to the installed `model_groups`
mapping. Review the configuration before starting services; see the
[README configuration guide](README.md#configure-the-deployment).

## Example: Qwen4

The configured CLI name is `qwen4-35b-a3b-fp8`, with the shorter alias `coder`.
Either works in commands. Its model directory is `Qwen4-35B-A3B-FP8`;
the directory name is not a CLI model name.

### Download the Docker image(s)

Images and model weights are separate downloads. Before starting, pull the
configured image for each model you intend to run:

- `VLLM_DOCKER_IMAGE` in `config/env` is the shared base image.
- `model_info.docker_image` in `config/config.yaml` overrides it for Qwen4.

For the Qwen4 image pinned in the supplied configuration, run:

```bash
docker pull \
  docker.io/vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
```

If you changed `model_info.docker_image`, use that exact reference instead.
Setup reports configured images and their local availability. After
installation, check for missing images and pull guidance with:

```bash
harinezumigel-llm-stack --check-config
```

Run the download commands yourself, using the configured digest-pinned
references. Confirm model and NVIDIA driver compatibility before selecting a
different image. The check does not pull images or download model weights.
When the check shows `docker pull` commands, it first reminds you to review
and accept the image publisher's license terms and any required access agreement.
Acceptance remains your responsibility; the check does not prompt or accept
licenses on your behalf.

### Download the model

Find the model repository/download page in the corresponding entry's
`model_info.upstream` in `config/config.yaml`. For Qwen4, the example points to
[Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8).
**Review and accept the upstream model's license terms before downloading or
using it.** If the repository requires gated access, complete its license/access
acceptance on Hugging Face and authenticate the CLI with `hf auth login`
before downloading. The installer does not accept licenses on your behalf.

Download the complete checkpoint, including weights, tokenizer, configuration,
and any required model code.

Store it under `MODEL_ROOT` using the entry's `model_info.model_dir`. With
`MODEL_ROOT=/opt/models` and the Hugging Face `hf` CLI available:

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir /opt/models/Qwen4-35B-A3B-FP8
```

Adjust the repository and destination to match your installed configuration.
`--check-config` reports configuration/image issues, not missing model files;
start and start dry-run checks report missing model directories.

### Review and start

Review the checkpoint code and dependencies and assess the risks before setting
Qwen4's `model_info.trust_remote_code: true`. You can enable it during setup
or edit the installed configuration. Enabling it permits model-provided code to
execute in the vLLM container; this is not an exhaustive safety audit.
The example's full-context memory fit is unverified; review context and GPU
memory settings for your hardware.

With the configured image and checkpoint already downloaded, preview and start
using `coder` (or substitute the full name `qwen4-35b-a3b-fp8`):

```bash
harinezumigel-llm-stack coder --start --dry-run
harinezumigel-llm-stack coder --start
```

## test_configured_models.py

The installer also provides `test_configured_models` on your `PATH` through
its `~/.local/bin` symlink. It tests configured models sequentially through
LiteLLM; preview without service changes:

```bash
test_configured_models --recreate --preview
```

Without `--preview`, actual tests stop configured services. Recreation includes
Caddy, LiteLLM and selected models; it requires confirmation and deletes
container-local data and Docker logs, but preserves Caddy's CA data. See the
[test_configured_models.py guide](README.md#test_configured_modelspy).

## Reinstall or update

Stop client traffic and running services before reinstalling; setup does not
stop them for you. To stop the configured services:

```bash
harinezumigel-llm-stack all --stop
```

Update the repository, review its examples and selected `INSTALL_ROOT`, then
rerun `python3 setup.py` from that checkout. If the installation
directory exists, setup explains what will be kept and requires typing `DELETE`
to proceed. It backs up current and legacy configuration files in `old_configs/`,
then removes everything except `logs/`, `install_logs/`, `old_configs/`, and
`sockets/`. Retaining sockets prevents unlinking endpoints of running backends.
Existing configuration backups are retained. Configuration is initialized from
the updated checkout examples, not restored automatically from backups.
If a backup fails, deletion does not proceed. Declining `DELETE` cancels setup
without changing the installation.
Mounted paths and symlinked installation directories are refused.
An existing unmarked, version 1, or TCP/native installation can be replaced
after confirmation, but its configuration is not migrated. Configuration-only
setup and the settings shortcut reject unsupported existing installations.
The version 2 marker is written after launcher installation, before the
configuration wizard.

## Logs and backups

Paths under the chosen installation root:

- `old_configs/` — private backups of replaced configuration files.
- `install_logs/` — retained copies of installer logs, when copying succeeds.
- `logs/` — private `setup_*.log` files and any legacy native LiteLLM logs.

Installer logs are written to `install_logs/` in the checkout and copied to
`/opt/hls_llm_stack/install_logs/` when possible. Setup writes a private
`setup_*.log` under `/opt/hls_llm_stack/logs/`; answers and secrets are not logged.
Keep configuration backups and service logs private; they can contain sensitive
data.
