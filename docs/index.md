---
layout: default
title: Home
---

# Local LLM workloads, one CLI

<p align="center">
  <img src="https://raw.githubusercontent.com/HarinezumIgel/RAG-LCC/main/docs/assets/AI_Igel.png" alt="Hedgehog mascot" width="160">
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/HarinezumIgel/harinezumigel-llm-stack/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Built with Bash](https://img.shields.io/badge/Built%20with-Bash-4EAA25?logo=gnubash&logoColor=white)](https://www.gnu.org/software/bash/)
[![Built with Docker](https://img.shields.io/badge/Built%20with-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Powered by NVIDIA](https://img.shields.io/badge/Powered%20by-NVIDIA-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Built with vLLM](https://img.shields.io/badge/Built%20with-vLLM-7C3AED)](https://github.com/vllm-project/vllm)
[![Built with LiteLLM](https://img.shields.io/badge/Built%20with-LiteLLM-FF6F61)](https://github.com/BerriAI/litellm)
[![Built with PyYAML](https://img.shields.io/badge/Built%20with-PyYAML-2C8EBB)](https://github.com/yaml/pyyaml)

> **New: Qwen4 support** — [Watch the live-command demo](https://raw.githubusercontent.com/HarinezumIgel/harinezumigel-llm-stack/main/assets/videos/qwen4-live-demo.mp4).

Manage a host-based [LiteLLM](https://github.com/BerriAI/litellm) proxy and
[vLLM](https://github.com/vllm-project/vllm) Docker backends with one CLI.
Select models or groups, check configuration, monitor startup, and inspect logs.

## Contents

- [Recent changes](#recent-changes)
- [Quick commands](#quick-commands)
- [Screenshots](#screenshots)
- [Videos](#videos)
- [RAG use case](#use-case-experiment-with-rag-encoders-and-rerankers)
- [How the components fit together](#how-the-components-fit-together)
- [LiteLLM security incident](#litellm-october-2026-incident)
- [Get started](#get-started)
  - [Qwen4 example](#qwen4-example)
- [Day-to-day commands](#day-to-day-commands)
- [Preflight checks](#preflight-checks)
- [Project resources](#project-resources)
- [Credits](#credits)
- [Important](#important)

## Recent changes

- **Qwen4:** the example uses an FP8 checkpoint, a pinned per-model image, and
  the Rust frontend. Its CLI alias is `coder`. The supplied checkpoint requires
  a reviewed
  `trust_remote_code: true` opt-in; full-context memory fit is unverified.
- **Installation:** choose `INSTALL_ROOT` in `config/env.example`, then run
  `python3 setup.py` to install and configure in one step. It links the command
  to the installed launcher and provides a separate `test_configured_models.py`
  command. Reinstalls require
  `DELETE`, preserve logs and configuration backups, and create a fresh venv.
- **Configuration discovery:** the installed launcher loads its own `config/env`
  without a shell export and rejects an `INSTALL_ROOT` that does not match its
  resolved installation directory.
- **Configuration checks:** `--check-config` validates settings and reports
  local image availability and registry updates without starting services.
  Missing images include `docker pull` guidance preceded by a license-acceptance
  reminder; no-newer-tag messages explain the applied filters.
- **Container reuse:** startup compares configured settings with stored Docker
  settings and provides a recreate command for differences. Privileged and
  remote-code settings trigger security warnings.
- **Preflight and cleanup:** image updates are reported without pulling.
  Docker log cleanup, including dry-run, requires sudo and rejects symlink paths.
- **Model loading:** `load_format` is now forwarded to vLLM when configured.
  Example models use `load_format: auto`.
- **`test_configured_models.py`:** `test_configured_models.py --recreate --preview`
  shows the plan without confirmation or service changes; actual tests stop
  configured services.

See the [changelog](https://github.com/HarinezumIgel/harinezumigel-llm-stack/blob/main/CHANGELOG.md)
and [full operating guide](https://github.com/HarinezumIgel/harinezumigel-llm-stack#readme).

## Quick commands

```bash
harinezumigel-llm-stack --list
harinezumigel-llm-stack --check-config
harinezumigel-llm-stack --status
harinezumigel-llm-stack coder --start --dry-run
harinezumigel-llm-stack coder --start
harinezumigel-llm-stack coder --stream-log
harinezumigel-llm-stack coder --stop
test_configured_models.py --recreate --preview
```

`--check-config` and `--status` must each be used alone. Dry-runs still perform
Docker, GPU, and potentially network checks. Setup installs the
`test_configured_models.py` command in `~/.local/bin`, pointing to the installed
script; run it from any directory, not the checkout copy.
Use `test_configured_models.py --preview` to preview tests without recreating
containers, or `test_configured_models.py --recreate --preview` to preview
recreation and tests. Neither preview changes services.

`coder` is the configured alias for `qwen4-35b-a3b-fp8`.
**Before starting, download both its Docker image and the complete Qwen4 LLM
checkpoint.** These are separate downloads; pulling the image does not replace
downloading the model weights, tokenizer, configuration, and required model code.
Store the checkpoint in `$MODEL_ROOT/Qwen4-35B-A3B-FP8`. Nothing is downloaded
automatically. Follow the [Qwen4 download instructions](https://github.com/Harinezumigel/harinezumigel-llm-stack/blob/main/INSTALL.md#example-qwen4),
accept the applicable license terms, and review the checkpoint code before
enabling the required `trust_remote_code` setting.

## Screenshots

### Starting the RAG group
![RAG group startup and memory check](https://raw.githubusercontent.com/HarinezumIgel/harinezumigel-llm-stack/main/assets/pics/start_group.png)

### Status of running models
![Model status](https://raw.githubusercontent.com/HarinezumIgel/harinezumigel-llm-stack/main/assets/pics/Status.png)

### Stopping the RAG group
![RAG group shutdown](https://raw.githubusercontent.com/HarinezumIgel/harinezumigel-llm-stack/main/assets/pics/Stop.png)

### Checking configuration
![Configuration check](https://raw.githubusercontent.com/HarinezumIgel/harinezumigel-llm-stack/main/assets/pics/Config_Check.png)

## Videos

- [Qwen4 live-command demo](https://raw.githubusercontent.com/HarinezumIgel/harinezumigel-llm-stack/main/assets/videos/qwen4-live-demo.mp4)
- [Qwen4 live-command demo (security copy)](https://raw.githubusercontent.com/HarinezumIgel/harinezumigel-llm-stack/main/assets/videos/qwen4-live-demo-security.mp4)
- [RAG group live-command demo](https://raw.githubusercontent.com/HarinezumIgel/harinezumigel-llm-stack/main/assets/videos/rag-group-live-demo.mp4)

## Use case: experiment with RAG encoders and rerankers

The example defines two groups: `rag` uses Qwen2.5-14B and BGE; `rag_old`
uses Mistral, Snowflake, and mMARCO. Both include Guard, Judge, and LiteLLM.

```yaml
model_groups:
  rag: [inference, guard, judge, bge-m3, bge-reranker-v2-m3, litellm]
  rag_old: [inference_old, guard, judge, mmarco-reranker, snowflake-embedder, litellm]
```

`--start` creates missing containers and reuses existing ones; stopping does not
delete them. Stop client traffic and the old workload before switching:

```bash
harinezumigel-llm-stack --group rag --stop &&
  harinezumigel-llm-stack --group rag_old --start
```

## How the components fit together

```text
Client
  -> LiteLLM proxy (host, example LAN port 4000)
    -> vLLM containers (example host bind 127.0.0.1)
      -> NVIDIA GPU and model files mounted from /opt/models
```

The CLI manages services; LiteLLM routes requests to backends. The client
coordinates any guard/inference/judge pipeline. See the
[security guide](https://github.com/HarinezumIgel/harinezumigel-llm-stack/blob/main/SECURITY.md)
before exposing services.

## LiteLLM October 2026 Incident

For detailed discussion of the LiteLLM October 2026 compromise,
forensic indicators, audit records, and project-specific mitigations,
see [project-specific mitigations](https://github.com/HarinezumIgel/harinezumigel-llm-stack/blob/main/security_incidents/litellm-oct-2026.md).

## Get started

1. Read the [requirements and installation guide](https://github.com/Harinezumigel/harinezumigel-llm-stack/blob/main/INSTALL.md),
   then run the combined installer/wizard from the repository root as your normal user:
   ```bash
   python3 setup.py
   ```
   Choose `INSTALL_ROOT` at the prompt (default `/opt/hls_llm_stack`).
   Use an absolute path ending in `hls_llm_stack`, at least two directories deep.
2. **Before starting, manually download the configured Docker image(s) and
   complete LLM checkpoint.** Review and accept their license terms and any
   required access agreements. Setup reports image availability but does not
   download images or models. Find the model download page in
   `model_info.upstream` and store files under `MODEL_ROOT` in the subdirectory
   named by `model_info.model_dir`.
3. Replace placeholder keys and review models, aliases, groups, and runtime
   settings using the
   [configuration guide](https://github.com/Harinezumigel/harinezumigel-llm-stack#configure-the-deployment).
4. Check the installed configuration and images:
   ```bash
   harinezumigel-llm-stack --check-config
   ```
   Missing images include pull commands and a license-review reminder.
   This check does not validate local model files; start/dry-run checks report
   missing model directories. Nothing is downloaded automatically.
5. Preview your selection with `--dry-run`, then start it.

Run the installed command from any directory. Active configuration is under
`$INSTALL_ROOT/config/`, not the checkout. No shell export of `INSTALL_ROOT`
is needed; its loaded value must match the launcher's installation location.
To change settings without reinstalling, use the installed wizard:

```bash
/opt/hls_llm_stack/venv/bin/python /opt/hls_llm_stack/src/setup.py --configure-only
```

Substitute your chosen root if different. Reinstalling instead requires typing
`DELETE`: setup backs up configuration, retains `logs/`, `install_logs/`, and
`old_configs/`, and replaces everything else, including the venv. Stop running
services first. Updated examples initialize the new configuration; backups are
not automatically restored.

### Qwen4 example

Use `coder` or its full configured name, `qwen4-35b-a3b-fp8`; the directory name
`Qwen4-35B-A3B-FP8` is not a CLI model name. Qwen4 uses its
`model_info.docker_image` override rather than the shared `VLLM_DOCKER_IMAGE`.
See [Qwen4 image and checkpoint downloads](https://github.com/Harinezumigel/harinezumigel-llm-stack/blob/main/INSTALL.md#example-qwen4)
for the explicit Docker pull and Hugging Face commands.

Review the checkpoint code and dependencies before enabling
`model_info.trust_remote_code: true`; this permits model-provided code to execute
in the container. The example's full-context memory fit is unverified.
With the configured image and checkpoint already downloaded:

```bash
harinezumigel-llm-stack coder --start --dry-run
harinezumigel-llm-stack coder --start
```

Starting a group does not stop other groups or unselected models. Stop the old
workload explicitly before switching if both cannot fit in memory.

## Day-to-day commands

Select individual models by name or alias, or use a group. For status and log
commands, see [Quick commands](#quick-commands); more options are in the
[CLI reference](https://github.com/Harinezumigel/harinezumigel-llm-stack#cli-reference).
To preview log cleanup and preview or run recreation:

```bash
harinezumigel-llm-stack --group rag --clean-log --dry-run
harinezumigel-llm-stack --group rag --start --recreate --dry-run
harinezumigel-llm-stack --group rag --start --recreate
```

Save diagnostics before cleaning logs. Recreation requires `rebuild: true` for
each selected backend and deletes container-local data; mounted model files
remain. Reused containers retain their original settings; comparison inspects
Docker configuration, not the live process.

## Preflight checks

- Starts and dry-runs check memory and NVIDIA image/driver compatibility; GB10
  can use shared system memory when GPU counters are unavailable.
- Dry-runs may access registries and run a short-lived compatibility container;
  images must already be local. No images or model files are downloaded.
- Group recreation can stop selected backends before later checks fail.
  Dry-run does not stop them or verify post-stop memory availability.

See the [full operating guide](https://github.com/Harinezumigel/harinezumigel-llm-stack#readme)
for configuration, recreation, networking, logs, and troubleshooting.

## Project resources

- [Source code and README](https://github.com/Harinezumigel/harinezumigel-llm-stack)
- [Environment example](https://github.com/Harinezumigel/harinezumigel-llm-stack/blob/main/config/env.example)
- [Model configuration example](https://github.com/Harinezumigel/harinezumigel-llm-stack/blob/main/config/config.yaml.example)
- [Changelog](https://github.com/Harinezumigel/harinezumigel-llm-stack/blob/main/CHANGELOG.md)
- [Contributing](https://github.com/Harinezumigel/harinezumigel-llm-stack/blob/main/CONTRIBUTING.md)
- [Report an issue](https://github.com/Harinezumigel/harinezumigel-llm-stack/issues)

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

## Important

Provided as is, without warranty. Read the
[disclaimer](https://github.com/Harinezumigel/harinezumigel-llm-stack#disclaimer)
and validate before production use. This project is not affiliated with
LLMStack (llmstack.ai / Promptly).

LiteLLM exposes an admin UI at `/ui`; do not assume API authentication hides it.
Restrict network access or block that route at a reverse proxy.
