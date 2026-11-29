import { describe, expect, test } from "bun:test";
import {
  initialReviewConflictState,
  reviewConflictReducer,
} from "./reviewConflict";

describe("review conflict alert state", () => {
  test("stays active while the queue refreshes after a first-writer conflict", () => {
    const conflicted = reviewConflictReducer(initialReviewConflictState, {
      type: "conflict",
    });

    expect(reviewConflictReducer(conflicted, { type: "refresh" }).active).toBe(
      true,
    );
  });

  test("clears only on explicit dismissal, successful decision, or identity change", () => {
    const conflicted = { active: true };

    for (const type of [
      "dismiss",
      "decision-succeeded",
      "identity-changed",
    ] as const) {
      expect(reviewConflictReducer(conflicted, { type }).active).toBe(false);
    }
  });
});
