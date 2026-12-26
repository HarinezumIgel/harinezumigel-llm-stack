# Security Policy

## Supported Versions

Only the latest release receives security fixes.

## Network Architecture & Security Isolation

vLLM containers use per-model Unix sockets, Docker's `none` network, private
IPC, and no published backend ports. Each
container receives only its own socket directory; the parent socket directory
is private to the launcher user. This does not isolate a model from data in
its other mounts or from processes running as that user.

LiteLLM uses Docker's `none` network and its socket callback. Caddy runs in a
separate Docker container with **host networking** and no published ports,
and forwards requests to LiteLLM over its Unix socket. Host networking reduces
network isolation: Caddy can reach host loopback services and external networks.
Firewall rules must restrict access to its host listeners. UFW filtering and
restart/reload behavior have not been verified; test the actual rules and do
not assume Docker or the launcher enforces them.

The launcher and `test_configured_models` refuse to run when their real or
effective UID is root. Run them as your normal user without sudo; individual
operations may separately request sudo. Managed containers are assigned the
invoking UID:GID. This does not make the Docker daemon rootless.

Caddy runs with a read-only root filesystem, all capabilities dropped, and
`no-new-privileges`. Its socket and Caddyfile mounts are read-only; its
persistent CA data mount is writable and private.
A read-only socket directory does not prevent Caddy sending requests to LiteLLM.
These controls reduce exposure, not the consequences of a Caddy compromise.

On each Caddy and LiteLLM start, the launcher displays the fixed container
security baseline. Before reusing a container, it checks that Docker's saved
configuration matches the expected image and local image ID, command, user,
network, IPC and PID settings, capabilities, security options, mounts, tmpfs,
process limit, logging and restart settings, and isolation controls such as
privileged mode, port publishing, automatic removal and devices. It also
checks the configured environment without displaying secrets. A mismatch or
missing required inspection data blocks reuse. Docker may omit optional
capability, port-binding or device settings; the launcher treats those as
unset. `--start --recreate` stops and removes only a container with this
installation's expected name and identity label. These checks cover Docker's
saved configuration, not the container's runtime behavior.

The default `https` mode uses Caddy's internal CA. Clients must explicitly
trust its root certificate and use the configured IP in their URL. The CA's
private key must remain secret. `http` and `both` are explicit choices; HTTP
transmits API keys and requests without encryption. In `both` mode HTTP is
not redirected to HTTPS. Caddy replaces incoming forwarding headers, but do
not rely on LiteLLM-side client-IP controls without independently testing them.
The unauthenticated `/__hls_ingress_ready` endpoint exposes only a fixed
readiness response.

### Request path

See the [architecture chart](ARCH_CHART.md) for the request path and the
orchestrator's control plane.

Only Caddy has host network access; LiteLLM and vLLM use Docker network `none`.

Socket permissions are verified on every startup health check (and when waiting
for LiteLLM): the socket directory must be owned by the launcher user with mode
`0700`, as must each per-socket directory. The socket must be a real socket
(not a symlink) owned by that user. The launcher tightens the socket itself to
`0600`. Existing user-owned per-socket directories with mode `0777` are
tightened to `0700`; other unsafe ownership or permissions abort startup.

Bind `CADDY_BIND_HOST` carefully, use a
strong `LITELLM_MASTER_KEY`, and restrict access to trusted clients.

### LiteLLM admin UI

LiteLLM serves an admin UI at `/ui`. Caddy blocks `/ui` and `/ui/*` by
default; `CADDY_ALLOW_UI=true` explicitly enables them. Restrict network
access to trusted clients and verify the resulting access controls.

### Firewall Rules (`ufw`)

The following UFW examples apply to a host-network listener and use port 4443,
the default `CADDY_HTTPS_PORT` (`CADDY_INGRESS_MODE=https`). Adjust the port to
your configured `CADDY_HTTPS_PORT` or `CADDY_HTTP_PORT`, and open only the
listeners your mode enables. They do **not** establish
adequate protection for a Docker-published proxy port.

#### Standard UFW Setup

* **Allow access from a specific LAN IP (Recommended):**
  Restrict proxy access exclusively to trusted machines (e.g., your workstation at `192.168.100.10`):
  ```bash
  sudo ufw allow from 192.168.100.10 to any port 4443 proto tcp comment 'Allow Caddy HTTPS from Dev Workstation'
  ```

* **Allow access from an entire LAN subnet:**
  ```bash
  sudo ufw allow from 192.168.100.0/24 to any port 4443 proto tcp comment 'Allow Caddy HTTPS from LAN'
  ```

* **Allow access from anywhere (Use with caution):**

  If you choose this option, protect LiteLLM with a strong `LITELLM_MASTER_KEY` or additional authentication layers:
  ```bash
  sudo ufw allow 4443/tcp comment 'Allow public Caddy HTTPS access'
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
containers and requires private IPC.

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

The stack now uses a different architecture: Caddy, LiteLLM, and vLLM run in
Docker containers. LiteLLM is no longer installed natively on the host; the
launcher runs on the host and manages the containers. See
[Network Architecture & Security Isolation](#network-architecture--security-isolation).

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

- This is a personal project maintained in my spare time. I may be unavailable for extended periods. I will investigate reported vulnerabilities when possible, but cannot promise response times or fixes.
- Contributors who report vulnerabilities will be credited in release notes, unless they prefer to remain anonymous.

## Scope

This tool manages local Docker containers running Caddy, LiteLLM, and vLLM, including their Unix domain sockets and configuration.

- Command injection via model names or configuration values
- Privilege escalation via `sudo` calls
- Unintended file modification or deletion
- Credential or API key exposure in logs or output

Issues in third-party dependencies (LiteLLM, vLLM, Docker) should be reported
to their respective upstream projects.
