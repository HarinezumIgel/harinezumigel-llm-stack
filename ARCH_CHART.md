# Architecture chart

The request path runs from top to bottom; responses return along the same path.
The right-side orchestrator is the host control plane for Caddy, LiteLLM, vLLM,
and their Unix sockets.

```text
  Client
    |
    | HTTPS by default; HTTP only when explicitly enabled
    v
  +----------------------------------+             +--------------------------------------+
  | Host firewall (UFW)              |             | harinezumigel-llm-stack.py           |
  | Operator allows trusted peers    |             | Host-side orchestrator; runs as user |
  +----------------+-----------------+             | Reads $INSTALL_ROOT/config/*         |
                   | TCP                           | Manages Caddy, LiteLLM, and vLLM     |
                   |                               | lifecycle, sockets, checks, logs     |
                   |                               |                                      |
                   |                               | Control pane for (re)create,         |
                   |                               | start, stop, group start             |
                   |                               | show and delete logs, config check   |
                   |                               +--------------------------------------+
                   |                                               |
                   v                                               |
  +----------------------------------+                             |
  | Caddy container                  |<............................+
  | Host network; no published ports |                             |
  | HTTPS default; HTTP is optional  |                             |
  +----------------+-----------------+                             |
                   | Unix socket:                                  |
                   | $INSTALL_ROOT/sockets/proxy/model.sock        |
                   v                                               |
  +----------------------------------+                             |
  | LiteLLM container                |                             |
  | Docker network "none"            |<........................... +
  | Authenticated proxy and socket   |                             |
  +----------------+-----------------+                             |
                   | One Unix socket per model:                    |
                   | $INSTALL_ROOT/sockets/m-<hash>/model.sock     |
                   v                                               |
  +----------------------------------+                             |
  | vLLM model containers            |                             |
  | Docker network "none"; private   |<........................... +
  | IPC; each gets its own socket    |
  +----------------+-----------------+
                   |
                   | Host resources mounted for inference
                   v
  +----------------------------------+
  | NVIDIA GPU and model files       |
  | e.g. $MODEL_ROOT/<model_dir>     |
  +----------------------------------+
```

Only Caddy has host network access. LiteLLM and vLLM communicate through Unix
sockets, not Docker network connections. The orchestrator does not coordinate
application-level inference, guard, judge, or RAG workflows.

See [SECURITY.md](SECURITY.md) for network, firewall, container, and model-code
security details.
