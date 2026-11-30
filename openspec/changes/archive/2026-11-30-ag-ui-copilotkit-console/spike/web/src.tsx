import { HttpAgent, type AgentSubscriber } from "@ag-ui/client";
import type { Interrupt, ResumeEntry } from "@ag-ui/core";
import { useState } from "react";
import { createRoot } from "react-dom/client";

function Spike() {
  const [agent] = useState(
    () => new HttpAgent({ url: new URL("/projected-agent", location.href).href }),
  );
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("Ready");
  const [text, setText] = useState("");
  const [phase, setPhase] = useState("");
  const [patches, setPatches] = useState(0);
  const [approval, setApproval] = useState<Interrupt>();

  async function run(resume?: ResumeEntry[]) {
    setRunning(true);
    setStatus("Streaming");
    const subscriber: AgentSubscriber = {
      onTextMessageContentEvent: ({ event }) => {
        setText((previous) => previous + event.delta + "\n");
      },
      onStateSnapshotEvent: ({ event }) => {
        if (typeof event.snapshot.phase === "string") setPhase(event.snapshot.phase);
      },
      onStateDeltaEvent: () => {
        setPatches((previous) => previous + 1);
      },
      onRunFinishedEvent: (result) => {
        if (result.outcome === "interrupt") {
          setApproval(result.interrupts[0]);
          setStatus("Awaiting approval");
        } else {
          setApproval(undefined);
          setStatus(result.outcome === "success" ? "Completed" : "Cancelled");
        }
      },
    };
    try {
      await agent.runAgent({ resume }, subscriber);
    } catch (error) {
      setStatus(error instanceof Error ? error.message : String(error));
    } finally {
      setRunning(false);
    }
  }

  function start() {
    agent.addMessage({ id: crypto.randomUUID(), role: "user", content: "Start the spike" });
    void run();
  }

  return (
    <main>
      <h1>AG-UI Spike</h1>
      <button disabled={status !== "Ready"} onClick={start}>Start</button>
      <button
        disabled={running || !approval}
        onClick={() => {
          if (approval) {
            void run([{
              interruptId: approval.id,
              status: "resolved",
              payload: { approved: true },
            }]);
          }
        }}
      >
        Approve and resume
      </button>
      <p role="status">{status}</p>
      <p>Phase: {phase || "none"}</p>
      <p>State deltas: {patches}</p>
      <pre aria-label="Assistant text">{text}</pre>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<Spike />);
