import type { AgentSubscriber } from "@ag-ui/client";
import type { BaseEvent, ResumeEntry } from "@ag-ui/core";
import * as Result from "effect/Result";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  initialProgress,
  reduceProgress,
  type ProgressState,
} from "../state/progress";
import { createRunAgent, type DecisionPayload } from "../api/runClient";
import { decodeOpenInterrupts, type OpenInterrupt } from "../api/agentApi";

type FinishedPhase =
  | { kind: "waiting"; interrupts: [OpenInterrupt, ...OpenInterrupt[]] }
  | { kind: "completed" | "cancelled" }
  | { kind: "unconfirmed" }
  | { kind: "failed"; code: string; retryable: boolean };

type RunPhase =
  | { kind: "idle" }
  | ({ threadId: string; progress: ProgressState } & (
      { kind: "running" | "cancelling" } | FinishedPhase
    ));

type RunContextValue = {
  phase: RunPhase;
  progress: ProgressState;
  threadId: string | null;
  interrupts: readonly OpenInterrupt[];
  running: boolean;
  errorCode: string | null;
  retryable: boolean;
  beginRun(
    threadId: string,
    documentIds: string[],
    primaryDocId: string,
    query: string,
    onText: (value: string) => void,
  ): Promise<FinishedPhase | undefined>;
  resumeRun(
    decisionAnswers: ReadonlyMap<string, DecisionPayload>,
    onText: (value: string) => void,
  ): Promise<FinishedPhase | undefined>;
  restoreInterrupts(
    threadId: string,
    interrupts: readonly OpenInterrupt[],
  ): void;
  cancelRun(): void;
  clearTransient(): void;
};

const RunContext = createContext<RunContextValue | null>(null);

export function RunProvider({ children }: { children: ReactNode }) {
  const [phase, setPhase] = useState<RunPhase>({ kind: "idle" });
  const agent = useMemo(() => createRunAgent(), []);
  const abortRef = useRef<AbortController | null>(null);
  const generation = useRef(0);

  useEffect(
    () => () => {
      generation.current += 1;
      abortRef.current?.abort();
      abortRef.current = null;
    },
    [],
  );

  const run = useCallback(
    async (
      threadId: string,
      resume: ResumeEntry[] | undefined,
      onText: (value: string) => void,
    ): Promise<FinishedPhase | undefined> => {
      if (abortRef.current) return;
      const runGeneration = ++generation.current;
      const abortController = new AbortController();
      abortRef.current = abortController;
      let progress: ProgressState = { ...initialProgress, status: "starting" };
      let outcome: FinishedPhase | undefined;
      const isCurrent = () => runGeneration === generation.current;
      setPhase({ kind: "running", threadId, progress });
      const subscriber: AgentSubscriber = {
        onTextMessageContentEvent: ({ event }) => {
          if (isCurrent() && !abortController.signal.aborted && !outcome) {
            onText(event.delta);
          }
        },
        onEvent: ({ event }) => {
          if (!isCurrent() || abortController.signal.aborted || outcome) return;
          progress = reduceProgress(progress, event as BaseEvent);
          setPhase({
            kind: "running",
            threadId,
            progress,
          });
        },
        onRunFinishedEvent: (result) => {
          if (!isCurrent() || outcome) return;
          if (result.outcome === "interrupt") {
            const decoded = decodeOpenInterrupts(result.interrupts);
            if (Result.isFailure(decoded)) {
              outcome = { kind: "unconfirmed" };
            } else {
              const [first, ...rest] = [...decoded.success];
              outcome = first
                ? { kind: "waiting", interrupts: [first, ...rest] }
                : { kind: "unconfirmed" };
            }
          } else {
            outcome = {
              kind: result.outcome === "success" ? "completed" : "cancelled",
            };
          }
        },
        onRunErrorEvent: ({ event }) => {
          if (!isCurrent() || outcome) return;
          const failure = event as typeof event & { retryable?: boolean };
          outcome = {
            kind: "failed",
            code: failure.code ?? "RUN_ERROR",
            retryable: failure.retryable === true,
          };
        },
      };
      try {
        await agent.runAgent(
          { abortController, ...(resume ? { resume } : {}) },
          subscriber,
        );
      } catch {
        // A closed transport is ambiguous until an authorized read reconciles it.
        outcome ??= { kind: "unconfirmed" };
      } finally {
        if (abortRef.current === abortController) abortRef.current = null;
      }
      if (!isCurrent()) return;
      const finished: FinishedPhase = outcome ?? { kind: "unconfirmed" };
      // EOF without a terminal event still closes this phase. Set the outcome
      // before publishing it so late subscriber callbacks are fenced as well.
      outcome = finished;
      setPhase({
        ...finished,
        threadId,
        progress: {
          ...progress,
          status:
            finished.kind === "unconfirmed" ? "unconfirmed" : finished.kind,
          activeStage:
            finished.kind === "unconfirmed"
              ? "checking"
              : finished.kind === "waiting"
                ? "waiting"
                : finished.kind === "completed"
                  ? "complete"
                  : finished.kind === "failed"
                    ? "failed"
                    : "cancelled",
        },
      });
      return finished;
    },
    [agent],
  );

  const beginRun = useCallback(
    async (
      threadId: string,
      documentIds: string[],
      primaryDocId: string,
      query: string,
      onText: (value: string) => void,
    ) => {
      if (abortRef.current || !documentIds.includes(primaryDocId)) return;
      agent.threadId = threadId;
      agent.setState({ allowedDocIds: [...documentIds], primaryDocId });
      agent.setMessages([]);
      agent.addMessage({
        id: crypto.randomUUID(),
        role: "user",
        content: query,
      });
      return run(threadId, undefined, onText);
    },
    [agent, run],
  );

  const resumeRun = useCallback(
    async (
      answers: ReadonlyMap<string, DecisionPayload>,
      onText: (value: string) => void,
    ) => {
      if (
        abortRef.current ||
        phase.kind !== "waiting" ||
        answers.size !== phase.interrupts.length
      ) {
        return;
      }
      const resume: ResumeEntry[] = [];
      for (const interrupt of phase.interrupts) {
        const answer = answers.get(interrupt.id);
        if (answer === undefined) return;
        resume.push({
          interruptId: interrupt.id,
          status: "resolved",
          payload: answer,
        });
      }
      return run(phase.threadId, resume, onText);
    },
    [phase, run],
  );

  const restoreInterrupts = useCallback(
    (threadId: string, current: readonly OpenInterrupt[]) => {
      if (abortRef.current) return;
      const [first, ...rest] = current;
      if (!first) {
        setPhase((existing) =>
          existing.kind === "waiting" ? { kind: "idle" } : existing,
        );
        return;
      }
      agent.threadId = threadId;
      agent.setMessages([]);
      // Resume accepts an optional exact projected AG-UI snapshot, not a start scope.
      agent.setState({
        status: "initialized",
        plan: [],
        step: 0,
        document_readiness: [],
      });
      setPhase({
        kind: "waiting",
        threadId,
        interrupts: [first, ...rest],
        progress: { ...initialProgress, status: "waiting" },
      });
    },
    [agent],
  );

  const cancelRun = useCallback(() => {
    if (!abortRef.current) return;
    abortRef.current.abort();
    setPhase((current) =>
      current.kind === "running"
        ? {
            kind: "cancelling",
            threadId: current.threadId,
            progress: { ...current.progress, status: "cancelling" },
          }
        : current,
    );
  }, []);

  const clearTransient = useCallback(() => {
    generation.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    agent.setMessages([]);
    agent.setState({});
    agent.threadId = "";
    setPhase({ kind: "idle" });
  }, [agent]);

  const value = useMemo<RunContextValue>(
    () => ({
      phase,
      progress: phase.kind === "idle" ? initialProgress : phase.progress,
      threadId: phase.kind === "idle" ? null : phase.threadId,
      interrupts: phase.kind === "waiting" ? phase.interrupts : [],
      running: phase.kind === "running" || phase.kind === "cancelling",
      errorCode: phase.kind === "failed" ? phase.code : null,
      retryable: phase.kind === "failed" && phase.retryable,
      beginRun,
      resumeRun,
      cancelRun,
      clearTransient,
      restoreInterrupts,
    }),
    [phase, beginRun, resumeRun, cancelRun, clearTransient, restoreInterrupts],
  );
  return <RunContext.Provider value={value}>{children}</RunContext.Provider>;
}

export function useRunConsole(): RunContextValue {
  const context = useContext(RunContext);
  if (!context)
    throw new Error("useRunConsole must be used inside RunProvider");
  return context;
}
