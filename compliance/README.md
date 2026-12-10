# Compliance Evidence Pack

> **NOT A CERTIFICATION.** This directory contains evidence scaffolding only.
> Nothing here asserts SOC 2, ISO 27001, GDPR, export-control, or HIPAA
> certification. An independent auditor must review, sample, and attest.

| File | Contents |
|------|----------|
| `soc2_control_mapping.md` | SOC 2 control mapping derived from `docs/SECURITY_HARDENING.md` |
| `gdpr_evidence.md` | GDPR control evidence derived from `docs/GDPR.md` |
| `export_controls_evidence.md` | Export-control evidence derived from `docs/EXPORT_CONTROLS.md` |

The machine-readable pack is built by `distllm.compliance.evidence_pack`
(`build_evidence_pack`). HIPAA controls there are flagged UNVERIFIED: no
HIPAA source document exists and DistLLM is not a HIPAA covered entity.
