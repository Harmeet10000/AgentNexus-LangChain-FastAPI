import { record } from "../../lib/record";
import { AlertCircle, Check, LoaderCircle } from "lucide-react";
import type { OperationState } from "../../hooks/useOperation";
import { Alert } from "../ui/alert";

const privateKey = /token|secret|password|cookie|authorization/i;

function DetailValue({ value }: { value: unknown }) {
  if (value == null) return <span>—</span>;
  if (typeof value === "string" || typeof value === "number")
    return <span>{value}</span>;
  if (typeof value === "boolean") return <span>{value ? "Yes" : "No"}</span>;
  if (Array.isArray(value)) {
    return value.length ? (
      <ul className="ws-values">
        {value.map((item, index) => (
          <li key={index}>
            <DetailValue value={item} />
          </li>
        ))}
      </ul>
    ) : (
      <span>No results</span>
    );
  }
  const fields = Object.entries(record(value) ?? {}).filter(
    ([key]) => !privateKey.test(key),
  );
  return (
    <dl className="ws-details">
      {fields.map(([key, item]) => (
        <div key={key}>
          <dt>
            {key.replace(/([a-z])([A-Z])/g, "$1 $2").replaceAll("_", " ")}
          </dt>
          <dd>
            <DetailValue value={item} />
          </dd>
        </div>
      ))}
    </dl>
  );
}

export function ResultView({ state }: { state: OperationState }) {
  switch (state.kind) {
    case "idle":
      return null;
    case "pending":
      return (
        <p className="ws-notice" role="status">
          <LoaderCircle className="ws-spin" size={16} /> Working…
        </p>
      );
    case "failure":
      if (state.error.kind === "cancelled") return null;
      return (
        <Alert>
          <AlertCircle size={16} />
          {state.error.message}
        </Alert>
      );
    case "success":
      if (state.data == null)
        return (
          <p className="ws-notice" role="status">
            <Check size={16} /> Done
          </p>
        );
      return (
        <div className="ws-result" aria-live="polite">
          <DetailValue value={state.data} />
        </div>
      );
  }
}
