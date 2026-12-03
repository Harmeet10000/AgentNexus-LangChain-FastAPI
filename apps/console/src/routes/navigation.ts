import { useRouterState } from "@tanstack/react-router";

const detailPages = new Set(["documents", "agent-saul", "crawler", "billing"]);

export function parseWorkspacePath(path: string): {
  section: string;
  detail?: string;
} {
  const route = path.replace(/^\/console(?:\/|$)/, "").replace(/\/$/, "");
  const [section, id, ...rest] = route.split("/");
  if (!section || !id || rest.length || !detailPages.has(section))
    return { section: route };
  try {
    const detail = decodeURIComponent(id);
    if (
      /^[a-z\d._:-]{1,255}$/i.test(detail) &&
      detail !== "." &&
      detail !== ".."
    ) {
      return { section, detail };
    }
  } catch {
    // Malformed escapes resolve through the unknown-route view.
  }
  return { section: route };
}

export function useWorkspacePath(): string {
  return useRouterState({ select: (state) => state.location.pathname });
}

export const accountRoute =
  /^(account|auth(?:\/.*)?|verify-email|reset-password)$/;

const opaqueId = /^[a-z\d._:-]{1,255}$/i;
const detailRoute = /^\/(documents|agent-saul|crawler|billing)\/([^/]+)$/;

export function validateReturnTo(value: unknown): string | undefined {
  if (typeof value !== "string" || !value.startsWith("/console"))
    return undefined;
  let target: URL;
  try {
    target = new URL(value, window.location.origin);
  } catch {
    return undefined;
  }
  if (
    target.origin !== window.location.origin ||
    target.search ||
    target.hash ||
    !target.pathname.startsWith("/console/")
  )
    return undefined;
  const localPath =
    target.pathname.slice("/console".length).replace(/\/$/, "") || "/";
  if (
    ["/", "/administration", "/search", "/retrieval-feedback"].includes(
      localPath,
    )
  )
    return target.pathname;
  const detail = detailRoute.exec(localPath);
  if (
    detail &&
    opaqueId.test(detail[2]!) &&
    detail[2] !== "." &&
    detail[2] !== ".."
  )
    return target.pathname;
  if (["/documents", "/agent-saul", "/crawler", "/billing"].includes(localPath))
    return target.pathname;
  return undefined;
}

export function workspaceCapabilities() {
  const setting = document.querySelector<HTMLMetaElement>(
    'meta[name="console-capabilities"]',
  )?.content;
  if (setting == null || setting === "__CONSOLE_CAPABILITIES__") {
    return { workspace: true, feedback: true };
  }
  const capabilities = setting.split(",");
  return {
    workspace: capabilities.includes("workspace"),
    feedback: capabilities.includes("feedback"),
  };
}
