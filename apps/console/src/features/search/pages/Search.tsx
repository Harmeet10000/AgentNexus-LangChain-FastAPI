import {
  ArrowUpRight,
  BookOpen,
  FileSearch,
  Layers,
  Plus,
  Search as SearchIcon,
} from "lucide-react";
import { useState, type FormEvent } from "react";
import { Link } from "@tanstack/react-router";
import * as Schema from "effect/Schema";
import { useTenantIdentity } from "../../account/components/TenantSelector";
import { Button } from "../../../components/ui/button";
import { Field, Input } from "../../../components/ui/form";
import { Page, Panel } from "../../../components/common/Page";
import { OperationFeedback } from "../../../components/common/OperationFeedback";
import { notifySearchFeedbackOutcome } from "../../../lib/notifications";
import { ResultView } from "../../../components/common/ResultView";
import { json } from "../../../lib/http/outcome";
import { useDecodedOperation } from "../../../hooks/useOperation";

const modes = {
  documents: {
    label: "Documents",
    action: "Search documents",
    path: "/api/v2/search",
    detail: "Find matching passages in the document corpus.",
  },
  documentContext: {
    label: "Document context",
    action: "Build context",
    path: "/api/v2/search/rag",
    detail: "Assemble ranked document passages into context for analysis.",
  },
  corpusAsk: {
    label: "Ask the corpus",
    action: "Ask question",
    path: "/api/v2/search/ask",
    detail: "Ask a question and inspect the supporting citations.",
  },
  legalAsk: {
    label: "Legal Q&A",
    action: "Ask legal question",
    path: "/api/v2/legal/ask",
    detail: "Ask a question within the legal corpus.",
  },
  index: {
    label: "Search index",
    action: "Search index",
    path: "/api/v2/search/hybrid",
    detail: "Retrieve passages indexed from submitted text.",
  },
  indexContext: {
    label: "Index context",
    action: "Build index context",
    path: "/api/v2/search/index/rag",
    detail: "Assemble matching passages from the search index.",
  },
} as const;
type Mode = keyof typeof modes;

const indexed = Schema.Struct({
  document_id: Schema.String,
  task_id: Schema.NullOr(Schema.String),
  status: Schema.String,
  duplicate: Schema.Boolean,
});
type IndexedReceipt = Schema.Schema.Type<typeof indexed>;
const task = Schema.Struct({
  task_id: Schema.String,
  status: Schema.String,
  document_id: Schema.optionalKey(Schema.NullishOr(Schema.String)),
  error: Schema.optionalKey(Schema.NullishOr(Schema.String)),
  result: Schema.optionalKey(
    Schema.NullishOr(Schema.Record(Schema.String, Schema.Unknown)),
  ),
});
type IngestionTask = Schema.Schema.Type<typeof task>;
const result = Schema.Struct({
  items: Schema.Array(
    Schema.Struct({
      chunk_id: Schema.String,
      document_id: Schema.String,
      title: Schema.String,
      content: Schema.String,
      chunk_index: Schema.optionalKey(Schema.Number),
      chunk_kind: Schema.optionalKey(Schema.String),
      clause_type: Schema.optionalKey(Schema.NullishOr(Schema.String)),
      chunk_metadata: Schema.optionalKey(
        Schema.Record(Schema.String, Schema.Unknown),
      ),
      quality_warnings: Schema.optionalKey(Schema.Array(Schema.Unknown)),
      graphiti_verified: Schema.optionalKey(Schema.Boolean),
      graph_indexed: Schema.optionalKey(Schema.Boolean),
      graph_indexed_at: Schema.optionalKey(Schema.NullishOr(Schema.String)),
      score: Schema.optionalKey(Schema.Number),
      rank: Schema.Number,
      feedback_capture_token: Schema.optionalKey(
        Schema.NullishOr(Schema.String),
      ),
    }),
  ),
  context: Schema.optionalKey(
    Schema.Array(
      Schema.Struct({
        document_id: Schema.String,
        title: Schema.String,
        content: Schema.String,
        chunk_indices: Schema.optionalKey(Schema.Array(Schema.Number)),
        chunk_metadata: Schema.optionalKey(
          Schema.Record(Schema.String, Schema.Unknown),
        ),
      }),
    ),
  ),
});
const answer = Schema.Struct({
  answer: Schema.String,
  confidence: Schema.String,
  evidence_policy: Schema.String,
  citations: Schema.Array(
    Schema.Struct({
      chunk_id: Schema.String,
      claim: Schema.String,
      clause_type: Schema.String,
      page_no: Schema.NullishOr(Schema.Number),
      document_id: Schema.optionalKey(Schema.NullishOr(Schema.String)),
      document_version: Schema.optionalKey(Schema.NullishOr(Schema.Number)),
      contract_index: Schema.optionalKey(Schema.NullishOr(Schema.Number)),
      pipeline_version: Schema.optionalKey(Schema.NullishOr(Schema.String)),
    }),
  ),
  coverage: Schema.optionalKey(Schema.Unknown),
  warnings: Schema.optionalKey(Schema.Array(Schema.Unknown)),
});
const searchResponse = Schema.Union([result, answer]);
type SearchResponse = Schema.Schema.Type<typeof searchResponse>;
const feedbackReceipt = Schema.Struct({
  signal_id: Schema.String,
  status: Schema.Literals(["pending_review", "reviewed"]),
  kind: Schema.Literals(["accepted", "rejected", "citation_clicked"]),
  query: Schema.String,
  served_chunk_ids: Schema.Array(Schema.String),
  served_document_ids: Schema.Array(Schema.String),
  evidence_policy: Schema.Literals([
    "mechanically_verified",
    "graph_indexed_only",
  ]),
});

export default function SearchWorkspace() {
  const { tenantId } = useTenantIdentity();
  return <SearchContent key={tenantId ?? "unselected"} />;
}

function SearchContent() {
  const [section, setSection] = useState<"query" | "index">("query");
  return (
    <Page
      title="Search"
      description="Find evidence in your documents or work with content in the search index."
    >
      <div className="ws-segment" aria-label="Search tools">
        <button
          type="button"
          aria-pressed={section === "query"}
          onClick={() => setSection("query")}
        >
          <FileSearch size={16} /> Search and ask
        </button>
        <button
          type="button"
          aria-pressed={section === "index"}
          onClick={() => setSection("index")}
        >
          <Layers size={16} /> Index content
        </button>
      </div>
      {section === "query" ? <SearchForm /> : <IndexContent />}
    </Page>
  );
}

function SearchForm() {
  const [mode, setMode] = useState<Mode>("documents");
  const [query, setQuery] = useState("");
  const operation = useDecodedOperation<SearchResponse>();
  const feedback =
    useDecodedOperation<Schema.Schema.Type<typeof feedbackReceipt>>();
  const feedbackBlocked =
    feedback.state.kind === "pending" ||
    (feedback.state.kind === "failure" &&
      feedback.state.error.kind === "ambiguous");
  const selected = modes[mode];
  const questions = mode === "corpusAsk" || mode === "legalAsk";
  const documentMode = !["index", "indexContext"].includes(mode);

  async function submitFeedback(
    captureToken: string | null | undefined,
    kind: "accepted" | "rejected",
  ) {
    if (!captureToken) return;
    const attemptId = crypto.randomUUID();
    const outcome = await feedback.runDecoded(
      "/api/v2/search/feedback",
      feedbackReceipt,
      json("POST", {
        capture_token: captureToken,
        kind,
        idempotency_key: attemptId,
      }),
    );
    notifySearchFeedbackOutcome(attemptId, outcome);
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    if (!query.trim()) return;
    const ids = String(data.get("documentIds") ?? "")
      .split(",")
      .map((id) => id.trim())
      .filter(Boolean);
    const jurisdiction = String(data.get("jurisdiction") ?? "").trim();
    const limit = Number(data.get("limit")) || 10;
    const body = questions
      ? {
          query: query.trim(),
          ...(ids.length ? { doc_ids_filter: ids } : {}),
          ...(jurisdiction ? { jurisdiction } : {}),
        }
      : {
          query: query.trim(),
          limit,
          ...(ids.length ? { metadata_filter: { document_ids: ids } } : {}),
        };
    await operation.runDecoded(
      selected.path,
      searchResponse,
      json("POST", body),
    );
  }

  const value =
    operation.state.kind === "success" ? operation.state.data : undefined;
  const parsed = value && "items" in value ? value : undefined;
  const response = value && "answer" in value ? value : undefined;

  return (
    <>
      <Panel title={selected.label} description={selected.detail}>
        <form onSubmit={(event) => void submit(event)}>
          <Field label="Search mode">
            <select
              value={mode}
              onChange={(event) => {
                operation.reset();
                setMode(event.target.value as Mode);
              }}
            >
              {Object.entries(modes).map(([value, option]) => (
                <option key={value} value={value}>
                  {option.label}
                </option>
              ))}
            </select>
          </Field>
          <Field label={questions ? "Question" : "Query"}>
            <textarea
              value={query}
              maxLength={1000}
              required
              onChange={(event) => {
                operation.reset();
                setQuery(event.target.value);
              }}
              placeholder={
                questions
                  ? "What would you like to know?"
                  : "Search for a topic, term, or passage"
              }
            />
          </Field>
          <div className="ws-grid" key={mode}>
            {documentMode && (
              <Field label="Document IDs, separated by commas (optional)">
                <Input name="documentIds" onChange={operation.reset} />
              </Field>
            )}
            {questions ? (
              <Field label="Jurisdiction (optional)">
                <Input name="jurisdiction" onChange={operation.reset} />
              </Field>
            ) : (
              <Field label="Result limit">
                <Input
                  type="number"
                  name="limit"
                  min={1}
                  max={100}
                  defaultValue={10}
                  onChange={operation.reset}
                />
              </Field>
            )}
          </div>
          <Button
            disabled={operation.state.kind === "pending" || !query.trim()}
          >
            <SearchIcon size={16} />
            {selected.action}
          </Button>
        </form>
        {!parsed && !response && (
          <OperationFeedback
            state={operation.state}
            label="Loading search results"
            lines={4}
          />
        )}
      </Panel>
      {parsed && (
        <Panel
          title="Ranked passages"
          description={`${parsed.items.length} ${parsed.items.length === 1 ? "result" : "results"}`}
        >
          {parsed.items.length === 0 && (
            <p>Try a broader query or remove the document filter.</p>
          )}
          <ul className="ws-list">
            {parsed.items.map((item) => (
              <li key={item.chunk_id} className="ws-motion-enter">
                <h3>
                  <span>{item.rank}.</span> {item.title}
                </h3>
                <p>{item.content}</p>
                <small>Document {item.document_id}</small>
                {item.feedback_capture_token && (
                  <div className="ws-actions">
                    {(["accepted", "rejected"] as const).map((kind) => (
                      <Button
                        key={kind}
                        type="button"
                        size="sm"
                        variant="outline"
                        disabled={feedbackBlocked}
                        onClick={() =>
                          void submitFeedback(item.feedback_capture_token, kind)
                        }
                      >
                        Mark {kind}
                      </Button>
                    ))}
                  </div>
                )}
              </li>
            ))}
          </ul>
          <ResultView state={feedback.state} />
          {parsed.context?.length ? (
            <details className="ws-disclosure">
              <summary>Assembled context</summary>
              <ul className="ws-list">
                {parsed.context.map((section, index) => (
                  <li key={`${section.document_id}:${index}`}>
                    <h3>{section.title}</h3>
                    <p>{section.content}</p>
                  </li>
                ))}
              </ul>
            </details>
          ) : null}
          {mode === "documents" && (
            <Button asChild variant="outline">
              <Link to="/retrieval-feedback">
                Open retrieval feedback <ArrowUpRight size={15} />
              </Link>
            </Button>
          )}
        </Panel>
      )}
      {response && (
        <Panel
          title="Answer"
          description={`Confidence: ${response.confidence}`}
        >
          <p className="ws-answer">{response.answer}</p>
          <h3 className="ws-subheading">
            <BookOpen size={17} /> Citations
          </h3>
          <ul className="ws-list">
            {response.citations.map((citation, index) => (
              <li key={`${citation.chunk_id}:${index}`}>
                <h3>
                  {citation.clause_type}
                  {citation.page_no == null
                    ? ""
                    : ` · page ${citation.page_no}`}
                </h3>
                <p>{citation.claim}</p>
              </li>
            ))}
          </ul>
        </Panel>
      )}
    </>
  );
}

function IndexContent() {
  const [taskId, setTaskId] = useState("");
  const ingest = useDecodedOperation<IndexedReceipt>();
  const status = useDecodedOperation<IngestionTask>();
  const receipt =
    ingest.state.kind === "success" ? ingest.state.data : undefined;
  const taskStatus =
    status.state.kind === "success" ? status.state.data : undefined;

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const fields = new FormData(form);
    const title = String(fields.get("title") ?? "").trim();
    const content = String(fields.get("content") ?? "").trim();
    if (!title || !content) return;
    const source = String(fields.get("source") ?? "").trim();
    const outcome = await ingest.runDecoded(
      "/api/v2/search/ingest",
      indexed,
      json("POST", {
        title,
        content,
        ...(source ? { source_uri: source } : {}),
      }),
    );
    if (outcome.kind === "success") {
      form.reset();
      setTaskId(outcome.data.task_id ?? "");
      if (outcome.data.task_id) {
        await status.runDecoded(
          `/api/v2/search/ingest/${encodeURIComponent(outcome.data.task_id)}`,
          task,
        );
      }
    }
  }

  return (
    <div className="ws-grid">
      <Panel
        title="Index source text"
        description="Add text so it can be retrieved by index search."
      >
        <form onSubmit={(event) => void submit(event)}>
          <Field label="Title">
            <Input name="title" required maxLength={500} />
          </Field>
          <Field label="Source URL (optional)">
            <Input name="source" type="url" maxLength={2048} />
          </Field>
          <Field label="Source content">
            <textarea name="content" required maxLength={1_000_000} />
          </Field>
          <Button disabled={ingest.state.kind === "pending"}>
            <Plus size={16} /> Queue indexing
          </Button>
        </form>
        {receipt ? (
          <p className="ws-notice" role="status">
            {receipt.duplicate
              ? `This source was already indexed or queued (status: ${receipt.status}).`
              : `Ingestion accepted (status: ${receipt.status}). ${receipt.task_id ? `Task ${receipt.task_id} is tracked below.` : "No pollable task ID was returned."}`}
          </p>
        ) : (
          <ResultView state={ingest.state} />
        )}
      </Panel>
      <Panel
        title="Check indexing progress"
        description="Look up the status of a submitted task."
      >
        <form
          onSubmit={(event) => {
            event.preventDefault();
            if (taskId.trim())
              void status.runDecoded(
                `/api/v2/search/ingest/${encodeURIComponent(taskId.trim())}`,
                task,
              );
          }}
        >
          <Field label="Task ID">
            <Input
              value={taskId}
              required
              onChange={(event) => {
                status.reset();
                setTaskId(event.target.value);
              }}
            />
          </Field>
          <Button variant="outline" disabled={status.state.kind === "pending"}>
            Check task
          </Button>
        </form>
        {taskStatus ? (
          <p className="ws-notice" role="status">
            {taskStatus.status}
            {taskStatus.error && ` · ${taskStatus.error}`}
          </p>
        ) : (
          <OperationFeedback
            state={status.state}
            label="Checking indexing status"
            lines={2}
          />
        )}
      </Panel>
    </div>
  );
}
