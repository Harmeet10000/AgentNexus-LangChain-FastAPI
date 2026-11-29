import type { AgentSubscriber, HttpAgent } from "@ag-ui/client";
import type { BaseEvent, Interrupt, ResumeEntry } from "@ag-ui/core";
import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  reduceProgress,
  initialProgress,
  type ProgressState,
} from "./progress";
import { createRunAgent } from "./client";
import type { DecisionPayload } from "./client";

type RunContextValue = {
  agent: HttpAgent;
  progress: ProgressState;
  threadId: string | null;
  interrupts: Interrupt[];
  running: boolean;
  errorCode: string | null;
  retryable: boolean;
  beginRun(
    threadId: string,
    documentIds: string[],
    query: string,
    onText: (value: string) => void,
  ): Promise<void>;
  resumeRun(
    answer: DecisionPayload | undefined,
    onText: (value: string) => void,
  ): Promise<void>;
  cancelRun(): void;
  clearTransient(): void;
};

const RunContext = createContext<RunContextValue | null>(null);

export function RunProvider({ children }: { children: ReactNode }) {
  const [progress, setProgress] = useState(initialProgress);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [documentScope, setDocumentScope] = useState<string[]>([]);
  const [interrupts, setInterrupts] = useState<Interrupt[]>([]);
  const [running, setRunning] = useState(false);
  const [errorCode, setErrorCode] = useState<string | null>(null);
  const [retryable, setRetryable] = useState(false);
  const agent = useMemo(() => createRunAgent(), []);
  const abortRef = useRef<AbortController | null>(null);
  const singleFlight = useRef(false);
  const generation = useRef(0);

  const run = useCallback(
    async (
      resume: ResumeEntry[] | undefined,
      onText: (value: string) => void,
    ) => {
      if (singleFlight.current) return;
      singleFlight.current = true;
      const runGeneration = generation.current;
      const abortController = new AbortController();
      abortRef.current = abortController;
      setErrorCode(null);
      setRetryable(false);
      setRunning(true);
      const subscriber: AgentSubscriber = {
        onTextMessageContentEvent: ({ event }) => {
          if (runGeneration === generation.current) onText(event.delta);
        },
        onEvent: ({ event }) => {
          if (runGeneration === generation.current)
            setProgress((current) =>
              reduceProgress(current, event as BaseEvent),
            );
        },
        onRunFinishedEvent: (result) => {
          if (runGeneration !== generation.current) return;
          if (result.outcome === "interrupt") setInterrupts(result.interrupts);
          else setInterrupts([]);
          setProgress((current) => ({
            ...current,
            activeNode: null,
            status:
              result.outcome === "interrupt"
                ? "waiting"
                : result.outcome === "success"
                  ? "completed"
                  : "cancelled",
          }));
        },
        onRunErrorEvent: ({ event }) => {
          if (runGeneration !== generation.current) return;
          const failure = event as typeof event & { retryable?: boolean };
          setErrorCode(failure.code ?? "RUN_ERROR");
          setRetryable(failure.retryable ?? false);
          setProgress((current) => ({
            ...current,
            activeNode: null,
            status: "failed",
          }));
        },
        onRunFailed: () => {
          if (runGeneration !== generation.current) return;
          if (abortController.signal.aborted) {
            setProgress((current) => ({
              ...current,
              activeNode: null,
              status: "cancelled",
            }));
            return;
          }
          setErrorCode("STREAM_FAILED");
          setRetryable(true);
          setProgress((current) => ({
            ...current,
            activeNode: null,
            status: "failed",
          }));
        },
      };
      try {
        await agent.runAgent({ abortController, resume }, subscriber);
      } finally {
        if (abortRef.current === abortController) abortRef.current = null;
        if (runGeneration === generation.current) {
          singleFlight.current = false;
          setRunning(false);
        }
      }
    },
    [agent],
  );

  const beginRun = useCallback(
    async (
      nextThreadId: string,
      documentIds: string[],
      query: string,
      onText: (value: string) => void,
    ) => {
      setProgress({ ...initialProgress, status: "starting" });
      setInterrupts([]);
      setThreadId(nextThreadId);
      setDocumentScope([...documentIds]);
      agent.threadId = nextThreadId;
      agent.setState({
        allowedDocIds: [...documentIds],
        primaryDocId: documentIds[0],
      });
      agent.setMessages([]);
      agent.addMessage({
        id: crypto.randomUUID(),
        role: "user",
        content: query,
      });
      await run(undefined, onText);
    },
    [agent, run],
  );

  const resumeRun = useCallback(
    async (
      answer: DecisionPayload | undefined,
      onText: (value: string) => void,
    ) => {
      if (!threadId) return;
      setProgress((current) => ({ ...current, status: "starting" }));
      // An interrupt answer resumes the checkpoint and must not carry the
      // initial RunScope. A dropped stream has no interrupt answer, so it starts
      // a fresh phase on the same thread and needs the original request scope;
      // the server reauthorizes that scope before using the checkpoint.
      const resume: ResumeEntry[] | undefined = interrupts.length
        ? interrupts.map((interrupt) => ({
            interruptId: interrupt.id,
            status: "resolved",
            payload: answer,
          }))
        : undefined;
      if (!resume?.length) {
        agent.setState({
          allowedDocIds: [...documentScope],
          primaryDocId: documentScope[0],
        });
      }
      await run(resume, onText);
    },
    [agent, documentScope, interrupts, run, threadId],
  );

  const cancelRun = useCallback(() => {
    abortRef.current?.abort();
    setProgress((current) => ({ ...current, status: "cancelled" }));
  }, []);

  const clearTransient = useCallback(() => {
    generation.current += 1;
    singleFlight.current = false;
    cancelRun();
    agent.setMessages([]);
    agent.setState({});
    agent.threadId = "";
    setThreadId(null);
    setDocumentScope([]);
    setInterrupts([]);
    setErrorCode(null);
    setRetryable(false);
    setErrorCode(null);
    setRetryable(false);
    setProgress(initialProgress);
  }, [agent, cancelRun]);

  const value = useMemo(
    () => ({
      agent,
      progress,
      threadId,
      interrupts,
      running,
      errorCode,
      retryable,
      beginRun,
      resumeRun,
      cancelRun,
      clearTransient,
    }),
    [
      agent,
      progress,
      threadId,
      interrupts,
      running,
      errorCode,
      retryable,
      beginRun,
      resumeRun,
      cancelRun,
      clearTransient,
    ],
  );
  return <RunContext.Provider value={value}>{children}</RunContext.Provider>;
}

export function useRunConsole(): RunContextValue {
  const context = useContext(RunContext);
  if (!context)
    throw new Error("useRunConsole must be used inside RunProvider");
  return context;
}
