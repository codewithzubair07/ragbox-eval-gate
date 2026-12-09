# On-Call Incident Escalation Matrix

Production outages are triaged by severity level and routed through PagerDuty.

- SEV-1 (complete outage or data leak): PagerDuty pages the primary and secondary SRE within 15 minutes; open Slack channel `#inc-war-room`.
- SEV-2 (degraded latency or partial collection failure): acknowledge within 30 minutes and post updates every hour in `#ops-alerts`.
- Every SEV-1 incident requires a blameless postmortem document within 48 hours of resolution, including action items with owners.
