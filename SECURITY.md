# Security and data handling

LabGuard is an offline research tool, not a security monitor, uptime guarantee,
or automated remediation service. Do not trigger shutdowns or other production
actions from these scores without independent, representative validation.

The benchmark never automatically fetches data. The Linux collector requires
explicit opt-in, opens a new owner-readable local file, and does not record
accounts, processes, IPs, hostnames, or absolute time. Duty cycles and
temperatures can still reveal usage patterns. Keep captures private and do not
attach them to issues or pull requests.

If available, use GitHub private vulnerability reporting for security issues.
Do not disclose real traces, secrets or exploit details publicly. CI checks
common raw-data paths, tests privacy boundaries and audits dependencies. These
checks are not a security certification.
