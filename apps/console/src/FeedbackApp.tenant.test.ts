import { test } from "bun:test";
import { setActiveTenantId } from "./api";
import { feedbackRequest } from "./FeedbackApp";
import { activateTenant, subscribeToTenantChanged } from "./tenantContext";

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function assertEqual<T>(actual: T, expected: T, message: string): void {
  assert(actual === expected, message);
}

function assertDeepEqual(
  actual: unknown,
  expected: unknown,
  message: string,
): void {
  assert(JSON.stringify(actual) === JSON.stringify(expected), message);
}

async function assertRejects(promise: Promise<unknown>): Promise<void> {
  let rejected = false;
  try {
    await promise;
  } catch {
    rejected = true;
  }
  assert(rejected, "expected request to reject after tenant transition");
}

test("feedback queue follows the shared tenant transition and clears stale state", async () => {
  const originalFetch = globalThis.fetch;
  const eventTarget = new EventTarget();
  let cleared = false;
  let requestHeaders = new Headers();
  const unsubscribe = subscribeToTenantChanged(() => {
    cleared = true;
  }, eventTarget);
  try {
    globalThis.fetch = async (_input, init) => {
      requestHeaders = new Headers(init?.headers);
      return new Response(JSON.stringify({ data: { items: [] } }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    };

    activateTenant("authorized-workspace-two", eventTarget);
    assertEqual(cleared, true, "tenant transition clears retrieval state");
    const result = await feedbackRequest<{ items: unknown[] }>(
      "/api/v2/search/feedback/queue?limit=50",
    );
    assertDeepEqual(result, { items: [] }, "queue payload is decoded");
    assertEqual(
      requestHeaders.get("X-Tenant-Id"),
      "authorized-workspace-two",
      "queue request uses the selected membership",
    );
    assertEqual(
      requestHeaders.get("X-Agent-Console"),
      "1",
      "queue request retains the console guard",
    );
  } finally {
    unsubscribe();
    globalThis.fetch = originalFetch;
    setActiveTenantId(null);
  }
});

test("changing tenant aborts in-flight retrieval feedback requests", async () => {
  const originalFetch = globalThis.fetch;
  const eventTarget = new EventTarget();
  try {
    activateTenant("authorized-workspace-one", eventTarget);
    let requestSignal: AbortSignal | undefined;
    globalThis.fetch = (_input, init) =>
      new Promise<Response>((_resolve, reject) => {
        requestSignal = init?.signal ?? undefined;
        requestSignal?.addEventListener(
          "abort",
          () => reject(requestSignal?.reason),
          { once: true },
        );
      });

    const pending = feedbackRequest<unknown>(
      "/api/v2/search/feedback/queue?limit=50",
    );
    activateTenant("authorized-workspace-two", eventTarget);

    assertEqual(
      requestSignal?.aborted,
      true,
      "old tenant signal aborts synchronously",
    );
    await assertRejects(pending);
  } finally {
    globalThis.fetch = originalFetch;
    setActiveTenantId(null);
  }
});
