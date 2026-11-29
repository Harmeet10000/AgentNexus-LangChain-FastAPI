export type ReviewConflictState = { active: boolean };

export type ReviewConflictAction =
  | { type: "conflict" }
  | { type: "refresh" }
  | { type: "dismiss" }
  | { type: "decision-succeeded" }
  | { type: "identity-changed" };

export const initialReviewConflictState: ReviewConflictState = {
  active: false,
};

export function reviewConflictReducer(
  state: ReviewConflictState,
  action: ReviewConflictAction,
): ReviewConflictState {
  switch (action.type) {
    case "conflict":
      return { active: true };
    case "refresh":
      return state;
    case "dismiss":
    case "decision-succeeded":
    case "identity-changed":
      return { active: false };
  }
}
