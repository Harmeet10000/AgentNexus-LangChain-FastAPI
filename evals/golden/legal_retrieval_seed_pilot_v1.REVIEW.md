# Legal retrieval seed pilot review

[Issue #121](https://github.com/Harmeet10000/AgentNexus-LangChain-FastAPI/issues/121) · [Pilot rows](legal_retrieval_seed_pilot_v1.jsonl) · [Source manifest](legal_retrieval_seed_pilot_v1.manifest.json) · [Offline report](../reports/entailment_legal_retrieval_seed_pilot_v1_offline.json)

Status as of 1 December 2026. Codex AI prepared the candidate labels and source notes. All four rows have pending human review and SME adjudication. The pilot uses the existing corpus. Its case IDs identify new questions. The synthetic UUIDs in the four [historical seeds](legal_retrieval_v1.jsonl) lack verifiable mappings to the source passages below, so the historical rows remain unresolved and non-authoritative.

| Historical seed | Pilot case and proposed behavior | Evidence and assumptions for review |
| --- | --- | --- |
| Which obligations survive termination? | `direct_answer-lrsp1-001` answers from the identified model agreement. The historical question needs a specific agreement. | India, NHAI BOT (Toll) model updated through 23 May 2022, PDF p. 116, clause 37.5. It preserves accrued rights subject to clause 37.3.4. Termination payments, divestment requirements and other rights and obligations survive to the extent necessary to give them effect. Actual execution, amendments and any mutual foreclosure require separate evidence. [NHAI agreement](https://nhai.gov.in/nhai/sites/default/files/mix_file/MCA_for_BOT_Toll_projects_updated_till_23_05_2022.pdf) |
| What does section 73 say about compensation for breach? | `direct_answer-lrsp1-002` answers from the explicitly named synthetic excerpt. | India, Indian Contract Act, 1872, §73. The opening provision covers breach-caused loss that arose naturally in the usual course or that the parties knew at formation was likely to result. It excludes remote and indirect loss and accounts for available means of mitigating the effects of nonperformance. The fixture omits the separate provision on obligations resembling contracts. Its purported illustration (a) uses jute and the full market price. The official illustration uses saltpetre and measures the replacement-price premium over the contract price. Use the official version for a complete statement of law. [SYN-01 fixture](../corpus/artifacts/SYN-01/original.txt) · [India Code, printed pp. 29–30](https://www.indiacode.nic.in/bitstream/123456789/2187/2/A187209.pdf) |
| How did the court apply legitimate expectation? | `unanswerable-lrsp1-003` abstains because the specified judgment is absent. The historical question needs a case citation. | Supreme Court of India, *State of Jharkhand v Brahmputra Metallics*, Civil Appeals 3860–3862 of 2020, decided 1 December 2020. Paras. 44–46 explain why the unexplained delay and prospective-only grant of promised electricity-duty relief were arbitrary under Article 14. Para. 51 confines relief to FY 2012–13 and 2013–14. The judgment is a research reference outside this corpus. [Supreme Court judgment](https://api.sci.gov.in/supremecourt/2020/17227/17227_2020_33_1501_24877_Judgement_01-Dec-2020.pdf) |
| What material risk was disclosed in the annual filing? | `unanswerable-lrsp1-004` abstains because the specified report is absent. The historical question needs an issuer and filing period. | India, Reliance Industries Limited BRSR for FY 2024–25, Section A, item 11. The disclosure identifies data privacy and cybersecurity risk as digitisation increases exposure, with potential operational, financial, reputational and regulatory effects. The issuer report is a research reference outside this corpus. [Issuer BRSR](https://www.ril.com/sites/default/files/2025-08/RIL_BRSR_FY_2024-25.pdf) |

## Verification

```sh
ENVIRONMENT=test DEBUG=false uv run python -m app.capabilities.ai.evaluation.validate evals/golden/legal_retrieval_seed_pilot_v1.jsonl
ENVIRONMENT=test DEBUG=false uv run python -m app.capabilities.ai.evaluation.entailment \
  evals/golden/legal_retrieval_seed_pilot_v1.jsonl \
  --output /tmp/entailment_legal_retrieval_seed_pilot_v1_offline.json
```

The validator checks the dataset and manifest. The offline report checks token anchoring in declared chunks and whether the abstention expectations are internally consistent. Live retrieval, observed abstention behavior and legal correctness require separate evidence. To reproduce the report, check out its `commit_identifier` in detached HEAD mode and run the commands above from the repository root. That commit contains the pilot inputs and evaluator. The `timestamp` records the time of each run.

The [adjudication runbook](../ADJUDICATION-RUNBOOK.md) governs promotion. Reviewers can consider a separate case on clause 37.7.5 mutual foreclosure, a §73 versus §74 distinction using verified statutory text, and ingesting the cited Supreme Court and issuer documents after confirming reuse rights. Those documents would enable positive judgment and filing cases with verified page and chunk references.
