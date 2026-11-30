import { test } from "bun:test";
import { act, createElement, type ReactNode } from "react";
import { Window } from "happy-dom";
import { LiveAnnouncement, TerminalRunError } from "./LiveAnnouncement";
import { TenantPicker } from "./TenantSelector";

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
    update(next: ReactNode) {
      act(() => root.render(next));
    },
    unmount() {
      act(() => root.unmount());
      container.remove();
    },
  };
}

test("tenant status persists empty before loading and mutates after resolution", () => {
  const view = mount(
    createElement(TenantPicker, {
      options: [],
      choice: "",
      loading: true,
      error: "",
      onSelect: () => {},
    }),
  );
  const status = view.container.querySelector('[role="status"]');
  assert(status, "the polite status node exists before tenant data resolves");
  assert(textContent(status) === "", "the status node starts empty");
  assert(status.getAttribute("aria-live") === "polite", "status is polite");
  assert(status.getAttribute("aria-atomic") === "true", "status is atomic");
  assert(
    status.getAttribute("aria-relevant") === "additions text",
    "text mutation is relevant",
  );

  view.update(
    createElement(TenantPicker, {
      options: [
        { tenantId: "one", displayName: "First workspace" },
        { tenantId: "two", displayName: "Second workspace" },
      ],
      choice: "two",
      loading: false,
      error: "",
      onSelect: () => {},
    }),
  );
  assert(
    view.container.querySelector('[role="status"]') === status,
    "the same live region remains mounted during the update",
  );
  assert(
    textContent(status) === "Current workspace: Second workspace.",
    "the resolved current workspace mutates the persistent region",
  );
  view.unmount();
});

test("reconnect status persists empty before the user starts a resume", () => {
  const view = mount(createElement(LiveAnnouncement, { message: "" }));
  const status = view.container.querySelector('[role="status"]');
  assert(status, "the polite status node exists before the resume action");
  assert(textContent(status) === "", "the status node starts empty");

  view.update(
    createElement(LiveAnnouncement, {
      message:
        "Reconnecting to the same session. The server will restore its checkpoint.",
    }),
  );
  assert(
    view.container.querySelector('[role="status"]') === status,
    "the live region is not replaced when resume starts",
  );
  assert(
    status.getAttribute("aria-atomic") === "true" &&
      textContent(status) ===
        "Reconnecting to the same session. The server will restore its checkpoint.",
    "the complete reconnect status is a text mutation in a polite region",
  );
  view.unmount();
});

test("terminal error mutates a persistent alert without moving focus", () => {
  const view = mount(createElement(TerminalRunError, { message: "" }));
  const focusAnchor = document.createElement("button");
  focusAnchor.textContent = "Resume this session";
  view.container.append(focusAnchor);
  focusAnchor.focus();

  const alert = view.container.querySelector('[role="alert"]');
  assert(alert, "the assertive alert exists before a run can fail");
  assert(textContent(alert) === "", "the alert starts empty");
  assert(alert.getAttribute("aria-live") === "assertive", "alert is assertive");
  assert(alert.getAttribute("aria-atomic") === "true", "alert is atomic");

  view.update(
    createElement(TerminalRunError, {
      message:
        "This run stopped with FINAL_REPORT_MISSING. It will not be retried automatically.",
    }),
  );
  assert(
    view.container.querySelector('[role="alert"]') === alert,
    "the error updates the pre-existing alert node",
  );
  assert(
    textContent(alert) ===
      "This run stopped with FINAL_REPORT_MISSING. It will not be retried automatically.",
    "the terminal explanation reaches the alert text",
  );
  assert(
    document.activeElement === focusAnchor,
    "announcing the terminal error leaves keyboard focus where it was",
  );
  assert(
    !view.container.querySelector("[tabindex], [autofocus]"),
    "the terminal explanation adds no focus target",
  );
  assert(
    textContent(view.container.querySelector('[aria-live="off"]')!) ===
      textContent(alert),
    "the visible copy is excluded from the live channel to prevent duplicates",
  );
  view.unmount();
});
