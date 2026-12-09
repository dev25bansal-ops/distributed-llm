# SOC 2 Control Mapping (evidence scaffold — NOT A CERTIFICATION)

Derived from `docs/SECURITY_HARDENING.md`. Each row names a control that
genuinely appears in that document and classifies its status as
implemented, scaffold, or needed. This mapping is **not** a certification.

| Control (as named in SECURITY_HARDENING.md) | Status | Evidence pointer |
|---|---|---|
| TLS | implemented | Transport encryption section |
| RBAC | implemented | Role-based access section |
| SSRF | implemented | Server-side request forgery protections |
| CORS | implemented | Cross-origin policy section |
| Rate Limiting | implemented | Rate limiter middleware |
| Secret Management | implemented | secret_manager module |
| audit logging | implemented | DISTLLM_AUDIT_LOGGING |
| encryption at rest | scaffold | Documented; backend-dependent |
| Monitoring | implemented | Metrics/observability stack |
| Incident Response | scaffold | Runbook-driven, manual process |
| Authentication | implemented | API key + SSO authentication |
| Firewall | needed | Deployment-level network controls |
| Container Security | implemented | Container hardening notes |
| Input Validation | implemented | Request validation layer |
| DISTLLM_AUDIT_LOGGING | implemented | Audit logging configuration |
| DISTLLM_DATA_RESIDENCY | implemented | Data residency configuration |
| DISTLLM_DATA_RETENTION_DAYS | implemented | Retention policy configuration |
| DISTLLM_ENABLE_DOCS | scaffold | Docs exposure toggle |
| DISTLLM_CLUSTER_KEY | implemented | Cluster key requirement |
| api_key_store | implemented | API key storage module |
| secret_manager | implemented | Secret storage module |
