# Security Policy

## Supported Versions

Only the latest release receives security fixes.

## Network Architecture & Security Isolation

The deployment is migrating to per-model Unix sockets. New vLLM containers use
Docker's `none` network, private IPC, and no published backend ports. Each
container receives only its own socket directory; the parent socket directory
is private to the launcher user. This does not isolate a model from data in
its other mounts or from processes running as that user.

LiteLLM uses Docker's `none` network and its socket callback. A host listener
forwards to its Unix socket, with no Docker-published port. It relies on UFW:
if UFW is disabled or its rules are absent, the listener may be reachable.
UFW filtering and restart/reload behavior have not been verified. Existing port-based
containers are not stopped or migrated automatically; inspect and stop them
explicitly when appropriate.
The listener forwards raw TCP without TLS and does not preserve the client's
source IP for LiteLLM. Do not rely on LiteLLM-side client-IP controls.

Isolated tests using the LiteLLM proxy and socket callback reached stand-in
backends through separate Unix sockets for chat, embeddings, streamed tool
calls, and reranking. A loopback-only test also forwarded a request through
the host ingress and LiteLLM to a socket backend. These tests do not validate
real models, production configuration, resource management, or UFW filtering.

Bind `LITELLM_BIND_HOST` carefully, use a
strong `LITELLM_MASTER_KEY`, and restrict access to trusted clients.

### LiteLLM admin UI

LiteLLM serves an admin UI at `/ui`. Do not assume API authentication hides or
protects that route. Restrict network access to trusted clients or block the
route at a reverse proxy, and verify the resulting access controls.

### Firewall Rules (`ufw`)

The following UFW examples apply to a host process. They do **not** establish
adequate protection for a Docker-published proxy port.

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
> Before enabling any Docker-published ingress, verify Docker-aware firewall
> guards and fail-closed behavior across restarts. Ordinary UFW incoming rules
> alone are not sufficient. New vLLM containers do not publish ports.

## Model remote code and container privileges

Each model can set these options under `model_info`:

```yaml
privileged: false
trust_remote_code: false
```

Both default to `false` when omitted. The socket launcher rejects privileged
containers and shared host IPC.

- **`trust_remote_code`:** Enables vLLM's `--trust-remote-code`, allowing
  model-provided code to execute in the container. Review the checkpoint code
  and its dependencies, assess the risks, and enable it only for a trusted
  source. The supplied Qwen4 checkpoint requires this opt-in to start with the
  current configuration. The launcher checks this requirement for selected
  models before starting them and explains the required opt-in. Leaving it
  disabled does not make the container image or other dependencies inherently
  safe.
- **`privileged`:** Docker's `--privileged` grants broad host access. The socket
  launcher rejects this setting. A non-privileged container can still run as root.

Containers may also have host resources, such as writable mounts,
available independently of these flags. Review the image and the complete
container configuration before trusting a model or deployment.

Reused containers retain their original settings. The launcher inspects
socket-container isolation and configured security settings and blocks reuse
if critical settings cannot be verified. It does not inspect the running
process or prove its effective behavior. Recreating a container removes its
container-local data; mounted model files are retained. The model entry must
have `rebuild: true` to permit `--start --recreate`.

## LiteLLM October 2026 Incident

For detailed discussion of the LiteLLM October 2026 compromise,
forensic indicators, audit records, and project-specific mitigations,
see:
- [Project-specific mitigations and incident response](security_incidents/litellm-oct-2026.md)


Here are the LiteLLM resources related to this security incident:

- [Upstream advisory](https://docs.litellm.ai/blog/security-incident-oct-21-2026)
- [Upstream investigation](https://docs.litellm.ai/blog/security-incident-oct-21-2026-attack-chain)


## NVIDIA backend image pinning

As of version `1.7.0/162 12/11/2026`, the example `VLLM_DOCKER_IMAGE` is pinned to:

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
