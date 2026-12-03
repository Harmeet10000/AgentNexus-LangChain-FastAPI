import { z } from "zod/v4";

// @ag-ui/client uses Zod schemas. Its default CSP probe calls Function(),
// which emits a securitypolicyviolation even when the call is caught. Configure
// Zod's non-JIT path before loading any app module that depends on AG-UI.
z.config({ jitless: true });

// Keep the Zod configuration ahead of the transitive @ag-ui/client import.
void import("./bootstrap");
