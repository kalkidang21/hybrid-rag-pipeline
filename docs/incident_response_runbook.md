# Engineering Incident Response Runbook

**Document ID:** RUN-ENG-12  
**Last Updated:** November 2026  
**Owner:** Site Reliability Engineering (SRE)

## 1. Severity Levels & Response SLAs

| Severity | Definition | Ack SLA | Communication Channel |
| :--- | :--- | :--- | :--- |
| **SEV-1** | Complete production outage, data loss risk, or critical security breach affecting >20% of customers. | **15 minutes** | `#sev1-war-room` + PagerDuty |
| **SEV-2** | Major feature degraded or latency >5x normal, workaround exists. | **1 hour** | `#incidents` |
| **SEV-3** | Minor bug or isolated customer issue with low business impact. | **Next business day** | Jira ticket |

During an active **SEV-1**, the Incident Commander must post an update on the public Status Page at least **every 30 minutes** until resolved.

## 2. Common Production Error Playbooks

### Error Code: ERR_DB_POOL_99
**Symptom:** API returns HTTP 503 with logs showing `ERR_DB_POOL_99: connection pool exhausted`.
**Immediate Mitigation:**
1. Check Grafana dashboard `Postgres-Primary-Connections` to identify the service holding idle transactions.
2. Run the safe connection recycle script: `scripts/recycle_pgbouncer.sh --drain-timeout 30s`.
3. Do **not** restart the primary database directly unless authorized by the Staff DBA on call.
4. Temporarily scale read-replica traffic using feature flag `FF_READ_REPLICA_FALLBACK=true`.

### Error Code: ERR_AUTH_JWT_401
**Symptom:** Sudden spike in user logouts across web and mobile apps.
**Immediate Mitigation:**
1. Verify JWKS key rotation status in AWS Secrets Manager (`prod/auth/jwks-active`).
2. If a bad key was pushed, roll back with `authctl keys rollback --previous`.

## 3. Blameless Postmortems
Every SEV-1 and SEV-2 incident requires a written **blameless postmortem** within **48 hours** of incident resolution. Postmortems focus on systemic improvements (monitoring, automation, guardrails), never blaming individuals.
