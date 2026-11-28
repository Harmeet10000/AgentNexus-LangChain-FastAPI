# Real-client data reopen guard

Status: **closed as not applicable to the personal MVP; real-client data remains prohibited**.

Owner decision: this repository is a personal MVP and has no real client. Task 7.3
therefore does not claim Gemini, extraction, embedding, generation, provider
retention, or legal/security sign-off. The absence of real-client data is the
scope reason for closing the MVP task; it is not evidence of provider approval.

## Mandatory reopen condition

Before introducing any real-client data, reopen task 7.3 and require a recorded,
explicit legal/security decision covering provider terms and handling for
extraction, embeddings, and generation, including retention and training
settings. Also review deletion and recovery behavior against that decision.
Until those decisions are recorded, production/example defaults for
`DELETION_POLICY_APPROVED` and `DELETION_LEGAL_SECURITY_APPROVED` must remain
`false`, and real-client data must not enter any provider or local corpus.

Synthetic and explicitly approved evaluation fixtures remain permitted for
development/staging rehearsals. Enabling deletion for such a rehearsal requires
both gates to be scoped to that disposable synthetic/dev target and reset after
the rehearsal. Such a drill does not close task 7.3 or authorize real-client
data.

This guard is durable project evidence for the reopen boundary, not a legal
opinion or provider sign-off.
