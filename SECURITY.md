# Security Policy

## Supported Versions

Only the latest release receives security fixes.

## Network Architecture & Security Isolation

`HarinezumIgel` uses a hybrid deployment model: **LiteLLM runs directly on the Docker host**, while **vLLM backends run inside isolated Docker containers** on the same machine.

Fresh setup defaults both `VLLM_BIND_HOST` and `VLLM_HOST` to `127.0.0.1`,
keeping backends on loopback. These values can be changed through `setup.py`,
including its installed `--configure-only` mode; loopback binding is not enforced.
LiteLLM's bind IP must be entered explicitly.

### Architecture Overview

```text
[ Client / Copilot ] (e.g., LAN / External)
         │
         ▼ (Port specified by LITELLM_PORT, e.g., 4000)
┌────────────────────────────────────────────────────────────┐
│ HOST SYSTEM                                                │
│                                                            │
│  [ LiteLLM Proxy ] (Binds to LITELLM_BIND_HOST)            │
│         │                                                  │
│         │ (Internal loopback routing: http://127.0.0.1)    │
│         ▼                                                  │
│  [ Docker Engine ]                                         │
│         │                                                  │
│         └──────► [ vLLM Container ] (Port 8000)            │
│                  (Binds ONLY to VLLM_BIND_HOST=127.0.0.1)  │
└────────────────────────────────────────────────────────────┘
```

### Security Rationale & Configuration Guidelines

1. **Expose Only LiteLLM:**
   In the recommended layout, clients connect to LiteLLM (`LITELLM_BIND_HOST`
   and `LITELLM_PORT`), not directly to vLLM.

2. **Isolate vLLM Backends:**
   * `VLLM_BIND_HOST` and `VLLM_HOST` **should remain set to `127.0.0.1`** when both LiteLLM and Docker reside on the same target host.
   * This prevents backend vLLM ports from leaking onto your LAN or public network interfaces via Docker port publishing.
   * **Warning:** Do not pair a LAN-facing `VLLM_HOST` with a loopback `VLLM_BIND_HOST`, as this will result in connection-refused errors.

3. **Access Control:**
   * Bind `LITELLM_BIND_HOST` carefully: use `127.0.0.1` for local-only access, a specific LAN IP (e.g., `192.168.100.50`) for trusted network access, or `0.0.0.0` with extreme caution.
   * Always secure your LiteLLM instance with a strong master key (`LITELLM_MASTER_KEY`) when opening it up beyond localhost.

### LiteLLM admin UI

LiteLLM serves an admin UI at `/ui`. Do not assume API authentication hides or
protects that route. Restrict network access to trusted clients or block the
route at a reverse proxy, and verify the resulting access controls.

### Firewall Rules (`ufw`)

With vLLM bound to `127.0.0.1`, only the LiteLLM proxy port (`4000` by default)
needs inbound client access.

#### Standard UFW Setup

* **Allow access from a specific LAN IP (Recommended):**
  Restrict proxy access exclusively to trusted machines (e.g., your workstation at `192.168.100.10`):
  ```bash
  sudo ufw allow from 192.168.100.10 to any port 4000 proto tcp comment 'Allow LiteLLM from Dev Workstation'
  ```

* **Allow access from an entire LAN subnet:**
  ```bash
  sudo ufw allow from 192.168.100.0/24 to any port 4000 proto tcp comment 'Allow LiteLLM from LAN'
  ```

* **Allow access from anywhere (Use with caution):**

  If this option is choosen, protect LiteLLM by a strong `LITELLM_MASTER_KEY` or additional authentication layers:
  ```bash
  sudo ufw allow 4000/tcp comment 'Allow public LiteLLM access'
  ```

#### Critical Security Note on Docker & UFW

> **❗ Docker iptables Bypass:**
> By default, Docker manages its own `iptables` rules and published container ports may bypass expected `ufw` filtering. As a result, a service exposed with a generic port mapping such as `-p 8000:8000` can become reachable even when `ufw` is configured to deny inbound access.
>
> The factory default is `VLLM_BIND_HOST=127.0.0.1` in `config/env`. With that
> setting, Docker publishes backend ports on loopback, for example
> `127.0.0.1:8001->8000/tcp`. Changing it through `setup.py` or editing the
> installed environment can expose backends; recreate affected containers to
> apply a bind change.
>
> `VLLM_BIND_HOST` controls port publication; `VLLM_HOST` controls how LiteLLM
> reaches the backends. Keep both at `127.0.0.1` for the recommended local layout.

> After deployment, verify with `docker ps` that all published ports appear as `127.0.0.1:<port>` rather than `0.0.0.0:<port>` or `<host-ip>:<port>`.

## Model remote code and container privileges

Each model can set these options under `model_info`:

```yaml
privileged: false
trust_remote_code: false
```

Both default to `false` when omitted. The launcher passes the corresponding
flag only when the setting is enabled for a new container.

- **`trust_remote_code`:** Enables vLLM's `--trust-remote-code`, allowing
  model-provided code to execute in the container. Review the checkpoint code
  and its dependencies, assess the risks, and enable it only for a trusted
  source. The supplied Qwen4 checkpoint requires this opt-in to start with the
  current configuration. The launcher checks this requirement for selected
  models before starting them and explains the required opt-in. Leaving it
  disabled does not make the container image or other dependencies inherently
  safe.
- **`privileged`:** Enables Docker's `--privileged`, granting broad host device
  access and weakening container isolation. Leave it disabled unless required
  and you accept the risks. This setting is separate from the container user:
  a non-privileged container can still run as root.

Containers may also have host resources, such as writable mounts or host IPC,
available independently of these flags. Review the image and the complete
container configuration before trusting a model or deployment.

The launcher warns when either setting is enabled in configuration or a reused
container, independently of `required_settings`, and identifies the source.
It displays the risk assessment
on a separate red line in color-capable terminals, and highlights enabled
settings in startup summaries. If a configured setting is still disabled in an
existing container, a separate note explains that recreation with the current
configuration will enable it and introduce those risks. The warning concerns
the enabled capability, not merely a configuration mismatch.
If the container retains an enabled setting that configuration disables,
the launcher recommends recreation to disable it. Recreation removes
container-local data; mounted model files are retained.
Reused containers retain their original
settings. For reused containers, the launcher uses `docker inspect` to read
the privileged setting and look for `--trust-remote-code` in the stored
container command. It also shows a side-by-side table of configured settings
that differ. Reuse is blocked if a model-declared required setting or a configured
security setting (`privileged` or `trust_remote_code`) differs or cannot be
verified; an already-running
container is not stopped automatically. Other inspection failures are warnings.
Metadata not stored in Docker
is omitted, and structured values are hidden except for common
speculative-decoding fields to avoid displaying arbitrary data. The launcher
does not inspect the running process or verify its effective behavior. To apply
a change, explicitly recreate the existing container with `--start --recreate`;
the model entry must have `rebuild: true`.

## LiteLLM October 2026 Incident

For detailed discussion of the LiteLLM October 2026 compromise,
forensic indicators, audit records, and project-specific mitigations,
see:
- [Project-specific mitigations and incident response](security_incidents/litellm-oct-2026.md)


Here are the LiteLLM resources related to this security incident:

- [Upstream advisory](https://docs.litellm.ai/blog/security-incident-oct-21-2026)
- [Upstream investigation](https://docs.litellm.ai/blog/security-incident-oct-21-2026-attack-chain)


## NVIDIA backend image pinning

As of version `1.7.0/160 12/11/2026`, the example `VLLM_DOCKER_IMAGE` is pinned to:

`nvcr.io/nvidia/vllm:26.11-py3@sha256:d773319054eae41f5eea626da6fd72bbdb747b39deaabcae36f62cae9453a0ae`

The tag is descriptive; the digest determines the selected content. Models can
override this shared image with `model_info.docker_image`, as Qwen4 does.
Backend launches and compatibility probes use each model's effective image.
Inspect the registry manifest and local `RepoDigests` without starting a container:

```bash
docker buildx imagetools inspect nvcr.io/nvidia/vllm:26.11-py3
docker image inspect nvcr.io/nvidia/vllm:26.11-py3 --format '{{json .RepoDigests}}'
```

Docker verifies downloaded manifests and layers against their content digests;
no separate manual image-file hash or custom download verifier is needed.
Digest pinning prevents tag drift, but does not establish that the pinned
image is free of malware or vulnerabilities, or authenticate its publisher
independently of the registry. Review NVIDIA advisories and image provenance
before approving an updated digest, and retain host-driver compatibility.

Existing deployments must update `VLLM_DOCKER_IMAGE` explicitly; updating the
repository example alone does not change installed configuration.
Existing containers keep their original image when reused. When changing to
a different approved image, explicitly recreate the affected containers.
Selecting the digest of the already deployed image does not require restarting
them merely to record the pin.

## Reporting a Vulnerability

**Please do not open a public GitHub issue for security vulnerabilities.**

Report vulnerabilities privately via one of these channels:

- **GitHub Security Advisories**: [Report a vulnerability](https://github.com/Harinezumigel/harinezumigel-llm-stack/security/advisories/new)
- **Email**: Open a private contact via the repository owner's GitHub profile

### What to include

- A description of the vulnerability and its potential impact
- Steps to reproduce or a proof-of-concept
- The version or commit you tested against
- Any suggested fixes, if you have them

### What to expect

- Acknowledgement within a few days
- A fix or mitigation will be worked on as soon as possible
- You will be credited in the release notes (unless you prefer to remain anonymous)

## Scope

This tool manages local Docker containers and LiteLLM processes.
Security issues in scope include:

- Command injection via model names or configuration values
- Privilege escalation via `sudo` calls
- Unintended file modification or deletion
- Credential or API key exposure in logs or output

Issues in third-party dependencies (LiteLLM, vLLM, Docker) should be reported
to their respective upstream projects.
