import {
  CheckCircle2,
  Clock3,
  FileText,
  FolderUp,
  RotateCcw,
  Search,
  Trash2,
} from "lucide-react";
import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Link } from "@tanstack/react-router";
import * as Schema from "effect/Schema";
import { useTenantIdentity } from "../../account/components/TenantSelector";
import { Button } from "../../../components/ui/button";
import { Field, Input } from "../../../components/ui/form";
import { Page, Panel } from "../../../components/common/Page";
import { ResultView } from "../../../components/common/ResultView";
import { json } from "../../../lib/http/outcome";
import { useDecodedOperation } from "../../../hooks/useOperation";

const documentStatus = Schema.Struct({
  doc_id: Schema.String,
  title: Schema.String,
  status: Schema.String,
  document_kind: Schema.String,
  chunk_count: Schema.Number,
  verified_chunk_count: Schema.Number,
  warning_count: Schema.Number,
  document_version: Schema.optionalKey(Schema.NullishOr(Schema.Number)),
  pipeline_version: Schema.optionalKey(Schema.NullishOr(Schema.String)),
  graph_indexed_at: Schema.optionalKey(Schema.NullishOr(Schema.String)),
  warnings: Schema.optionalKey(Schema.Array(Schema.Unknown)),
  graph_relationships: Schema.optionalKey(Schema.NullishOr(Schema.Unknown)),
  fidelity: Schema.optionalKey(Schema.NullishOr(Schema.Unknown)),
});
type DocumentStatus = Schema.Schema.Type<typeof documentStatus>;
const uploadReceipt = Schema.Struct({
  doc_id: Schema.String,
  status: Schema.String,
  task_id: Schema.optionalKey(Schema.NullishOr(Schema.String)),
  duplicate: Schema.Boolean,
  object_uri: Schema.optionalKey(Schema.NullishOr(Schema.String)),
  document_kind: Schema.optionalKey(Schema.NullishOr(Schema.String)),
  chunk_count: Schema.optionalKey(Schema.NullishOr(Schema.Number)),
  warning_count: Schema.optionalKey(Schema.Number),
  warnings: Schema.optionalKey(Schema.Array(Schema.Unknown)),
});
type UploadReceipt = Schema.Schema.Type<typeof uploadReceipt>;
const deletionStatus = Schema.Struct({
  doc_id: Schema.String,
  deleted: Schema.Boolean,
  event_type: Schema.optionalKey(Schema.NullishOr(Schema.String)),
  policy_gate: Schema.Struct({
    approved: Schema.Boolean,
    soft_window_days: Schema.Number,
    tombstone_retention_days: Schema.Number,
  }),
  actor_id: Schema.optionalKey(Schema.NullishOr(Schema.String)),
  deleted_at: Schema.optionalKey(Schema.NullishOr(Schema.String)),
  version_range: Schema.optionalKey(
    Schema.NullishOr(Schema.Array(Schema.Number)),
  ),
  retention_days: Schema.optionalKey(Schema.NullishOr(Schema.Number)),
});
type DeletionStatus = Schema.Schema.Type<typeof deletionStatus>;
const deletionReceipt = Schema.Struct({
  doc_id: Schema.String,
  tenant_id: Schema.String,
  outcome: Schema.Literals(["deleted", "already_deleted"]),
  actor_id: Schema.String,
  removed: Schema.Record(Schema.String, Schema.Number),
});
const recoveryReceipt = Schema.Struct({
  doc_id: Schema.String,
  tenant_id: Schema.String,
  outcome: Schema.Literals(["recovered", "already_recovered"]),
  actor_id: Schema.String,
});

export default function Documents({
  initialDocumentId,
}: { initialDocumentId?: string } = {}) {
  const { tenantId, options } = useTenantIdentity();
  const canRecover = options.some(
    (entry) => entry.tenantId === tenantId && entry.canManageCorpus === true,
  );
  return (
    <DocumentWorkspace
      key={JSON.stringify([tenantId, initialDocumentId])}
      canRecover={canRecover}
      initialDocumentId={initialDocumentId?.trim() ?? ""}
    />
  );
}

function DocumentWorkspace({
  canRecover,
  initialDocumentId,
}: {
  canRecover: boolean;
  initialDocumentId: string;
}) {
  const [documentId, setDocumentId] = useState(initialDocumentId);
  const [selected, setSelected] = useState(initialDocumentId);
  const [confirm, setConfirm] = useState<"delete" | "recover" | null>(null);
  const upload = useDecodedOperation<UploadReceipt>();
  const status = useDecodedOperation<DocumentStatus>();
  const deletion = useDecodedOperation<DeletionStatus>();
  const mutation = useDecodedOperation<
    | Schema.Schema.Type<typeof deletionReceipt>
    | Schema.Schema.Type<typeof recoveryReceipt>
  >();

  const readDocument = useCallback(
    (id: string) => {
      const path = documentPath(id);
      return Promise.all([
        status.runDecoded(`${path}/status`, documentStatus),
        deletion.runDecoded(`${path}/deletion-status`, deletionStatus),
      ]);
    },
    [status.runDecoded, deletion.runDecoded],
  );

  useEffect(() => {
    if (initialDocumentId) void readDocument(initialDocumentId);
  }, [initialDocumentId, readDocument]);

  async function open(id: string) {
    const requested = id.trim();
    if (!requested) return;
    setDocumentId(requested);
    setSelected(requested);
    setConfirm(null);
    mutation.reset();
    await readDocument(requested);
  }

  async function submitUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const response = await upload.runDecoded(
      "/api/v2/documents/upload",
      uploadReceipt,
      {
        method: "POST",
        body: new FormData(form),
      },
    );
    if (response.kind !== "success") return;
    form.reset();
    await open(response.data.doc_id);
  }

  async function changeDocument(action: "delete" | "recover") {
    if (!selected) return;
    const path = documentPath(selected);
    const result = await mutation.runDecoded(
      action === "delete" ? path : `${path}/recover`,
      action === "delete" ? deletionReceipt : recoveryReceipt,
      json(action === "delete" ? "DELETE" : "POST"),
    );
    setConfirm(null);
    if (result.kind === "success" || result.error.kind === "ambiguous") {
      await readDocument(selected);
    }
  }

  const details =
    status.state.kind === "success" ? status.state.data : undefined;
  const tombstone =
    deletion.state.kind === "success" ? deletion.state.data : undefined;
  const receipt =
    upload.state.kind === "success" ? upload.state.data : undefined;
  const ready =
    details &&
    ["completed", "completed_with_warnings"].includes(details.status);
  const changePending = mutation.state.kind === "pending";
  const actionAllowed = tombstone?.deleted
    ? canRecover
    : tombstone?.policy_gate.approved === true && details != null;

  return (
    <Page
      title="Documents"
      description="Add source material, check ingestion, and manage its lifecycle."
    >
      <div className="ws-grid">
        <Panel
          title="Upload a document"
          description="Track this file using the document ID issued at upload."
        >
          <form onSubmit={(event) => void submitUpload(event)}>
            <Field label="Source file">
              <Input name="file" type="file" required />
            </Field>
            <Button disabled={upload.state.kind === "pending"}>
              <FolderUp size={16} /> Upload document
            </Button>
          </form>
          {receipt ? (
            <p className="ws-notice" role="status">
              <Clock3 size={16} />
              {receipt.duplicate
                ? "This document already exists. Its latest status is shown below."
                : `Upload accepted (${formatStatus(receipt.status)}). Check ingestion status before using it in review.`}
            </p>
          ) : (
            <ResultView state={upload.state} />
          )}
        </Panel>
        <Panel
          title="Find by document ID"
          description="Open a document you uploaded or received a reference to."
        >
          <form
            onSubmit={(event) => {
              event.preventDefault();
              void open(documentId);
            }}
          >
            <Field label="Document ID">
              <Input
                value={documentId}
                onChange={(event) => setDocumentId(event.target.value)}
                required
              />
            </Field>
            <Button variant="outline" disabled={changePending}>
              <Search size={16} /> Check status
            </Button>
          </form>
        </Panel>
      </div>
      {selected && (
        <Panel
          title={details?.title ?? "Document details"}
          description={selected}
        >
          {tombstone?.deleted ? (
            <p className="ws-notice">
              This document has been removed from active retrieval.
            </p>
          ) : details ? (
            <>
              <p className="ws-notice" role="status">
                {ready ? <CheckCircle2 size={16} /> : <Clock3 size={16} />}
                {formatStatus(details.status)}
              </p>
              <dl className="ws-metrics">
                <div>
                  <dt>Document type</dt>
                  <dd>{formatStatus(details.document_kind)}</dd>
                </div>
                <div>
                  <dt>Chunks</dt>
                  <dd>{details.chunk_count}</dd>
                </div>
                <div>
                  <dt>Verified chunks</dt>
                  <dd>{details.verified_chunk_count}</dd>
                </div>
                <div>
                  <dt>Warnings</dt>
                  <dd>{details.warning_count}</dd>
                </div>
              </dl>
            </>
          ) : (
            <ResultView state={status.state} />
          )}
          {deletion.state.kind === "failure" && (
            <ResultView state={deletion.state} />
          )}
          {tombstone &&
            !tombstone.deleted &&
            !tombstone.policy_gate.approved && (
              <p className="ws-notice">
                Deletion is currently unavailable under the workspace policy.
              </p>
            )}
          <div className="ws-actions ws-controls">
            <Button
              variant="outline"
              type="button"
              disabled={changePending}
              onClick={() => void open(selected)}
            >
              <RotateCcw size={15} /> Refresh
            </Button>
            {ready && !tombstone?.deleted && (
              <Button asChild variant="outline">
                <Link to="/agent-saul">
                  <FileText size={15} /> Open review
                </Link>
              </Button>
            )}
            {actionAllowed &&
              tombstone &&
              tombstone.event_type !== "hard_purge" && (
                <Button
                  variant={tombstone.deleted ? "outline" : "destructive"}
                  type="button"
                  disabled={changePending}
                  onClick={() =>
                    setConfirm(tombstone.deleted ? "recover" : "delete")
                  }
                >
                  {tombstone.deleted ? (
                    <RotateCcw size={15} />
                  ) : (
                    <Trash2 size={15} />
                  )}
                  {tombstone.deleted ? "Recover document" : "Remove document"}
                </Button>
              )}
          </div>
          {confirm && (
            <div className="ws-confirm">
              <h3>
                {confirm === "delete"
                  ? "Remove this document?"
                  : "Recover this document?"}
              </h3>
              <p>
                {confirm === "delete"
                  ? `Retrieval will stop using this document. Recovery is available for up to ${tombstone?.policy_gate.soft_window_days ?? 0} days under the current policy.`
                  : "Recovery returns this document to the active workspace if its retention period permits it."}
              </p>
              <div className="ws-actions">
                <Button
                  type="button"
                  variant="outline"
                  disabled={changePending}
                  onClick={() => setConfirm(null)}
                >
                  Keep current state
                </Button>
                <Button
                  type="button"
                  variant={confirm === "delete" ? "destructive" : "default"}
                  disabled={changePending}
                  onClick={() => void changeDocument(confirm)}
                >
                  {confirm === "delete"
                    ? "Confirm removal"
                    : "Confirm recovery"}
                </Button>
              </div>
            </div>
          )}
          <ResultView
            state={
              mutation.state.kind === "success"
                ? { ...mutation.state, data: null }
                : mutation.state
            }
          />
        </Panel>
      )}
    </Page>
  );
}

function documentPath(id: string) {
  return `/api/v2/documents/${encodeURIComponent(id)}`;
}

function formatStatus(status: string) {
  return status.replaceAll("_", " ");
}
