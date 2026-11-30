import { test } from "bun:test";
import { act, createElement, type ReactNode } from "react";
import { Window } from "happy-dom";
import type { Interrupt } from "@ag-ui/core";
import { DecisionGate } from "./DecisionGate";

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function textContent(element: Element): string {
  return element.textContent ?? "";
}

const dom = new Window();
Object.assign(globalThis, {
  window: dom,
  document: dom.document,
  navigator: dom.navigator,
  HTMLElement: dom.HTMLElement,
  Element: dom.Element,
  Node: dom.Node,
  IS_REACT_ACT_ENVIRONMENT: true,
});
const { createRoot } = await import("react-dom/client");

function mount(initial: ReactNode) {
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  act(() => root.render(initial));

  return {
    container,
    unmount() {
      act(() => root.unmount());
      container.remove();
    },
  };
}

test("pending announcement persists outside the busy controls subtree", async () => {
  let resolveSubmit!: () => void;
  let submitCalls = 0;
  const submitFinished = new Promise<void>((resolve) => {
    resolveSubmit = resolve;
  });
  const interrupt = {
    id: "interrupt-1",
    reason: "plan_approval",
    message: "Approve this plan",
    responseSchema: {},
  } as Interrupt;
  const view = mount(
    createElement(DecisionGate, {
      interrupt,
      busy: false,
      onSubmit: () => {
        submitCalls += 1;
        return submitFinished;
      },
    }),
  );

  const liveRegion = view.container.querySelector('[role="status"]');
  assert(liveRegion, "the persistent status region exists before submission");
  assert(textContent(liveRegion) === "", "the status region starts empty");
  assert(
    !liveRegion.closest('[aria-busy="true"]'),
    "the status region is outside the busy controls subtree",
  );

  const approve = Array.from(
    view.container.querySelectorAll<HTMLButtonElement>("button"),
  ).find((button) => textContent(button) === "Approve plan");
  assert(approve, "the approval control exists");
  act(() => {
    approve.click();
  });

  assert(submitCalls === 1, "submission starts once");
  assert(
    view.container.querySelector('[aria-busy="true"]'),
    "the controls subtree becomes busy while the request is pending",
  );
  assert(approve.disabled, "decision controls remain disabled while pending");
  assert(
    textContent(liveRegion) === "Decision pending server confirmation…",
    "the persistent live region receives the pending announcement",
  );
  const visiblePending = Array.from(view.container.querySelectorAll("p")).find(
    (paragraph) =>
      textContent(paragraph) === "Decision pending server confirmation…",
  );
  assert(visiblePending, "the visible pending text remains rendered");
  assert(
    visiblePending.getAttribute("aria-live") === "off",
    "the visible copy is excluded from the live channel",
  );

  await act(async () => {
    resolveSubmit();
    await submitFinished;
  });
  assert(
    textContent(liveRegion) === "",
    "the persistent live region clears after the request settles",
  );
  assert(
    !view.container.querySelector('[aria-busy="true"]'),
    "the controls subtree is no longer busy after the request settles",
  );
  view.unmount();
});

test("decision errors update one persistent alert without moving focus", async () => {
  let rejectSubmit!: (reason?: unknown) => void;
  let firstSubmission!: Promise<void>;
  let submitCalls = 0;
  const interrupt = {
    id: "interrupt-error",
    reason: "plan_approval",
    message: "Approve this plan",
    responseSchema: {},
  } as Interrupt;
  const view = mount(
    createElement(DecisionGate, {
      interrupt,
      busy: false,
      onSubmit: () => {
        submitCalls += 1;
        if (submitCalls === 1) {
          firstSubmission = new Promise<void>((_resolve, reject) => {
            rejectSubmit = reject;
          });
          return firstSubmission;
        }
        return Promise.resolve();
      },
    }),
  );

  const alert = view.container.querySelector('[role="alert"]');
  assert(alert, "the persistent decision alert exists initially");
  assert(textContent(alert) === "", "the decision alert starts empty");
  assert(
    !alert.closest('[aria-busy="true"]'),
    "the decision alert is outside every busy controls subtree",
  );
  assert(
    view.container.querySelectorAll('[aria-live="assertive"]').length === 1,
    "only one assertive live channel is mounted",
  );

  const approve = Array.from(
    view.container.querySelectorAll<HTMLButtonElement>("button"),
  ).find((button) => textContent(button) === "Approve plan");
  assert(approve, "the approval control exists");
  approve.focus();
  act(() => {
    approve.click();
  });
  assert(submitCalls > 0, "the first submission starts once");
  assert(approve.disabled, "decision controls remain disabled while pending");

  await act(async () => {
    rejectSubmit(new Error("Decision submission was refused by the server."));
    await firstSubmission.catch(() => undefined);
  });
  assert(
    textContent(alert) === "Decision submission was refused by the server.",
    "the persistent alert receives the decision error",
  );
  assert(
    view.container.querySelectorAll('[aria-live="assertive"]').length === 1,
    "the error does not add a duplicate assertive live channel",
  );
  const visibleError = Array.from(
    view.container.querySelectorAll('p[aria-live="off"]'),
  ).find(
    (paragraph) =>
      textContent(paragraph) ===
      "Decision submission was refused by the server.",
  );
  assert(visibleError, "the visible decision error remains rendered");
  assert(
    visibleError.getAttribute("aria-live") === "off",
    "the visible error copy is excluded from the live channel",
  );
  assert(
    document.activeElement === approve,
    "announcing the decision error leaves keyboard focus unchanged",
  );

  act(() => {
    approve.click();
  });
  assert(submitCalls > 1, "the next submission is still available");
  assert(
    textContent(alert) === "",
    "the alert clears when the next submission starts",
  );
  await act(async () => {});
  assert(textContent(alert) === "", "the alert remains clear after success");
  view.unmount();
});
