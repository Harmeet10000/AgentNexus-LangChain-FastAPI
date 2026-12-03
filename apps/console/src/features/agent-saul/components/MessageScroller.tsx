import type { ReactNode } from "react";
import {
  MessageScroller as ShadcnMessageScroller,
  MessageScrollerButton,
  MessageScrollerContent,
  MessageScrollerProvider,
  MessageScrollerViewport,
} from "../../../components/ui/message-scroller";

export function MessageScroller({
  children,
  reducedMotion,
}: {
  children: ReactNode;
  reducedMotion: boolean;
}) {
  return (
    <MessageScrollerProvider
      autoScroll
      defaultScrollPosition="end"
      scrollEdgeThreshold={48}
      scrollPreviousItemPeek={48}
    >
      <ShadcnMessageScroller className="max-h-[34rem] min-h-32 rounded-xl bg-[#f8f8f5] text-sm leading-7 text-ink">
        <MessageScrollerViewport
          aria-label="Assistant response"
          className="p-4"
        >
          <MessageScrollerContent className="gap-4">
            {children}
          </MessageScrollerContent>
        </MessageScrollerViewport>
        <MessageScrollerButton behavior={reducedMotion ? "instant" : "smooth"}>
          Jump to latest
        </MessageScrollerButton>
      </ShadcnMessageScroller>
    </MessageScrollerProvider>
  );
}
