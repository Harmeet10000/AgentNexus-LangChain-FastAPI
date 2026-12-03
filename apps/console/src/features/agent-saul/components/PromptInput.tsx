import type { FormEvent, KeyboardEvent as ReactKeyboardEvent } from "react";
import { Button } from "../../../components/ui/button";
import {
  InputGroup,
  InputGroupAddon,
  InputGroupTextarea,
} from "../../../components/ui/input-group";

export function PromptInput({
  value,
  pending,
  running,
  blocked,
  locked,
  maxLength,
  onChange,
  onSubmit,
  onKeyDown,
}: {
  value: string;
  pending: boolean;
  running: boolean;
  blocked: boolean;
  locked: boolean;
  maxLength: number;
  onChange(value: string): void;
  onSubmit(event: FormEvent<HTMLFormElement>): void;
  onKeyDown(event: ReactKeyboardEvent<HTMLTextAreaElement>): void;
}) {
  const disabled = pending || running || locked;
  return (
    <form onSubmit={onSubmit} className="space-y-2">
      <label htmlFor="review-question" className="block text-sm font-semibold">
        Review question
      </label>
      <InputGroup>
        <InputGroupTextarea
          id="review-question"
          value={value}
          disabled={disabled}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={onKeyDown}
          maxLength={maxLength}
          rows={5}
          aria-describedby="review-question-help review-question-count"
          placeholder="For example: identify termination rights and notice obligations, with supporting clauses."
        />
        <InputGroupAddon>
          <p id="review-question-help" className="text-xs text-muted">
            Press Ctrl+Enter or Meta+Enter to submit. Shift+Enter adds a line.
          </p>
          <span id="review-question-count" className="text-xs text-muted">
            {value.length}/{maxLength}
          </span>
          <Button
            type="submit"
            disabled={disabled || blocked || !value.trim()}
            className="min-h-10 rounded-lg bg-forest px-4 text-sm font-semibold text-white hover:bg-[#1d4b3c] disabled:cursor-not-allowed disabled:bg-[#aab7b0]"
          >
            {pending ? "Preparing review…" : "Start document review"}
          </Button>
        </InputGroupAddon>
      </InputGroup>
    </form>
  );
}
