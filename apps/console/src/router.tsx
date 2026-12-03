import { createRouter } from "@tanstack/react-router";
import { routeTree } from "./routeTree.gen";
import type { ConsoleRouterContext } from "./routerContext";

export function createConsoleRouter(context: ConsoleRouterContext) {
  return createRouter({
    routeTree,
    basepath: "/console",
    context,
    defaultPreload: false,
    scrollRestoration: true,
  });
}

export type ConsoleRouter = ReturnType<typeof createConsoleRouter>;

declare module "@tanstack/react-router" {
  interface Register {
    router: ConsoleRouter;
  }
}
