# Event discovery for the retrieval roadmap

| Actor | Command | Event or decision | Identity |
|---|---|---|---|
| User and retrieval loop | Ask for evidence | A retrieval stage exceeded its attributed budget | Stage and document class are dimensions. The structured log has no durable event ID. |
| Retrieval loop | Evaluate sustained degradation | Retrieval budget degradation alerted | One log emission per threshold window in a process. No replay ID. |
| Evaluation operator | Compare retrieval or generation arms | Record an adoption decision by document class | Versioned baseline and comparison report |
| Console/API user and reviewer | Submit and review retrieval feedback | Append a candidate signal, then an immutable promote/reject fact | Server-issued UUID; tenant-scoped audit entity |

The retrieval loop degrades the affected ask once a budget is exhausted.
A sustained threshold raises an alert with counts by stage and document class.
Pilot shutdown is a separate operational decision.

Generated preamble and section hydration defaults follow recorded adoption
evidence. Feedback candidates cannot change the golden set before review.
The full AG-UI console remains optional. The authenticated HTTP capture and
review endpoints expose the minimal signal contract and stable identity needed
by the feedback loop without coupling evaluation integrity to the console.
