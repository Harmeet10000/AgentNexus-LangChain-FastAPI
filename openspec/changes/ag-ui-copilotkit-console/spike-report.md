# Wave 1 AG-UI and CopilotKit spike report

**Decision.** Use the FastAPI-mounted Python bridge with the application projection from D2. The spike exercised the Python adapter against a deterministic graph with one human approval. Production authorization, checkpoint persistence, and provider configuration remain later-wave work.

## Python SSE

Both endpoints use CopilotKit's `LangGraphAGUIAgent` and `add_langgraph_fastapi_endpoint`. The original run returned text using `TEXT_MESSAGE_START`, `TEXT_MESSAGE_CONTENT`, and `TEXT_MESSAGE_END`, then closed with `RUN_FINISHED` and an interrupt outcome. The outcome carried a native interrupt ID and the approval JSON Schema. A second POST, using the same thread, a new run ID, and that interrupt ID in `resume[]`, emitted approval text and finished successfully.

| Endpoint | Observed state on the initial run |
| --- | --- |
| `/agent` | `STATE_SNAPSHOT` events. The stock pinned adapter emitted zero `STATE_DELTA` events. |
| `/projected-agent` | The same snapshots plus one typed `STATE_DELTA`, projected from an explicit test graph event. The patch replaces `/phase` with `awaiting_approval`. |

The native interrupt reason was `langgraph:interrupt` and it lacked a top-level `message`. On resume the bridge emitted text before its first state snapshot, and its successful `RUN_FINISHED` omitted `outcome`. These observations identify the production encoder work for the Agent Saul domain interrupt and ordered resynchronization. The spike's explicit patch demonstrates SSE interoperability with an RFC 6902 delta.

## Browser verification

Headless Chromium loaded the Vite bundle from the same FastAPI origin and ran **Start** → **Approve and resume**. The page displayed the initial assistant message, counted one state delta, enabled the approval button, and then displayed the approval response, `Phase: done`, and `Completed`. The browser reported no page errors.

TypeScript and Vite passed in a bounded scratch install of the dependencies imported by the spike page. The full npm install exceeded its time limit while downloading and extracting packages. The scratch build omitted the unused `@copilotkit/react-core` package from its temporary manifest and kept every dependency used by the page at the same direct versions. The checked-in spike manifest and lockfile include the exact CopilotKit React pin. The demo verifies `HttpAgent` interoperability with the Python bridge. At the time of the spike, a production CopilotKit provider configuration remained to be verified; ADR-006 supersedes that open question and approves the existing direct AG-UI client for production.

## Checkpoint identity

`aget_state()` returned `metadata.step=1`, a non-empty checkpoint ID, `next=("ask",)`, and a task at `("__pregel_pull", "ask")`. The interrupt appears both in `snapshot.interrupts` and that task's `interrupts`, with the same native `Interrupt.id`. A fresh compiled graph over the existing saver returned the same paused shape. Resume cleared the interrupt and advanced to step 2 and a new checkpoint ID.

This is a checkpoint reopen in one process with `InMemorySaver`. The risk around durable, cross-process task ordering remains with the production checkpointer. The D3 fallback records the public ID on the checkpoint record if stable ordering cannot be reproduced.

## Exact pins

| Runtime | Packages |
| --- | --- |
| Python | `ag-ui-langgraph==0.0.48`, `ag-ui-protocol==1.0.0`, `copilotkit==0.1.97` |
| Spike frontend | `@ag-ui/client@1.0.5`, `@ag-ui/core@1.0.5`, `@copilotkit/react-core@1.90.2`, `react@19.3.1`, `react-dom@19.3.1` |

`uv lock --check --offline` passed and the pinned Python modules imported successfully. The spike's Node lockfile resolved offline from cached package metadata. The React spike drives the app's own endpoint through `HttpAgent` and reserves the CopilotKit React SDK pin for the console evaluation.

## Reproduce

From the repository root, build the throwaway page and then run the spike app.

```bash
cd openspec/changes/ag-ui-copilotkit-console/spike/web
npm ci --ignore-scripts
npm run typecheck
npm run build
```

```bash
uv run --no-sync uvicorn \
  --app-dir openspec/changes/ag-ui-copilotkit-console/spike \
  backend:app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/`, select **Start**, then **Approve and resume**. The standalone Python probes are `uv run --no-sync python openspec/changes/ag-ui-copilotkit-console/spike/client.py` while the server is running and `uv run --no-sync python openspec/changes/ag-ui-copilotkit-console/spike/inspect_state.py`.
