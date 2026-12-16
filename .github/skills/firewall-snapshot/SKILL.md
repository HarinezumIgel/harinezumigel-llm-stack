---
name: firewall-snapshot
description: Capture firewall rules before changing iptables, nftables, UFW, or Docker networking that may modify firewall rules.
---

# Firewall snapshots

Before any operation that can change firewall rules, including temporary
iptables rules and Docker network or port-publishing changes:

1. Identify the active firewall backends and managers. Do not assume Docker
   traffic is governed solely by UFW.
2. Create a timestamped snapshot directory outside the repository, preferably
   in the session workspace. Restrict it to the current user or root; use
   `umask 077`. Firewall configuration may contain sensitive network details.
3. Save the complete active IPv4 and IPv6 iptables rules with `iptables-save`
   and `ip6tables-save`. Also save the complete nftables ruleset with
   `nft list ruleset` when nftables is in use, and capture any active legacy
   iptables backend separately.
4. If UFW is installed, save its verbose and numbered status and its relevant
   persistent configuration and rule files. Capture equivalent active runtime
   and persistent rules for any other firewall manager in use.
5. Record the time, host, backend, and snapshot commands. Check their exit
   statuses and confirm the snapshot files were written. If an active backend
   cannot be identified or captured, stop before making changes and report the
   failure; do not treat a partial snapshot as complete.

Obtain any required approval before making changes. Afterward, capture a
second snapshot and compare it with the first, explaining intended and
unexpected differences. Packet counters and concurrent Docker activity may
change independently; do not claim a complete match without checking.

Never automatically restore firewall snapshots: restoration can interrupt
connections or overwrite concurrent changes. Keep snapshots private and out
of version control, and do not publish their contents.
