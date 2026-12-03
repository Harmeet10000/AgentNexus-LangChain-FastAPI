import { LoaderCircle } from "lucide-react";
import type { OperationState } from "../../hooks/useOperation";
import { Skeleton } from "../ui/skeleton";
import { ResultView } from "./ResultView";

export function OperationFeedback({
  state,
  label,
  lines = 3,
}: {
  state: OperationState;
  label: string;
  lines?: number;
}) {
  if (state.kind !== "pending") return <ResultView state={state} />;

  return (
    <div
      className="ws-loading-placeholder"
      role="status"
      aria-label={label}
      aria-busy="true"
    >
      <span className="ws-loading-label">
        <LoaderCircle size={16} aria-hidden="true" />
        {label}
      </span>
      <div className="ws-loading-lines" aria-hidden="true">
        {Array.from({ length: lines }, (_, index) => (
          <Skeleton
            key={index}
            style={{ width: index === lines - 1 ? "62%" : "100%" }}
          />
        ))}
      </div>
    </div>
  );
}
