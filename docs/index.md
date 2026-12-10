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
- [Day-to-day commands](#day-to-day-commands)
- [Preflight checks](#preflight-checks)
- [Project resources](#project-resources)
- [Credits](#credits)
- [Important](#important)

## Recent changes

- **Configuration checks:** `--check-config` validates settings and reports
  local image availability and registry updates without starting services.
- **Qwen4:** the example uses an FP8 checkpoint, a pinned per-model image, and
  the Rust frontend. The supplied checkpoint requires a reviewed
  `trust_remote_code: true` opt-in; full-context memory fit is unverified.
- **Container reuse:** startup compares configured settings with stored Docker
  settings and provides a recreate command for differences. Privileged and
  remote-code settings trigger security warnings.
- **Preflight and cleanup:** image updates are reported without pulling.
  Docker log cleanup, including dry-run, requires sudo and rejects symlink paths.
- **Model checker:** `--recreate --preview` shows the plan without confirmation
  or service changes; actual model checks stop configured services.
- **Model loading:** `load_format` is now forwarded to vLLM when configured.
  Example models use `load_format: auto`.

See the [changelog](https://github.com/HarinezumIgel/harinezumigel-llm-stack/blob/main/CHANGELOG.md)
and [full operating guide](https://github.com/HarinezumIgel/harinezumigel-llm-stack#readme).

## Quick commands

```bash
harinezumigel-llm-stack --list
harinezumigel-llm-stack --check-config
harinezumigel-llm-stack --status
harinezumigel-llm-stack --group rag --start --dry-run
harinezumigel-llm-stack --group rag --start
harinezumigel-llm-stack guard --stream-log
harinezumigel-llm-stack --group rag --stop
python src/test_configured_models.py --recreate --preview
```

`--check-config` and `--status` must each be used alone. Dry-runs still perform
Docker, GPU, and potentially network checks. The model-checker command is run
from the checkout; omit `--recreate` to preview ordinary checks.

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
   then run `python3 setup.py` from the repository root to install and configure.
2. Download complete model files and the selected vLLM image; setup does not
   download them.
3. Review models, aliases, groups, and runtime settings using the
   [configuration guide](https://github.com/Harinezumigel/harinezumigel-llm-stack#configure-the-deployment).
4. Preview your selection with `--dry-run`, then start it.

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
