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
