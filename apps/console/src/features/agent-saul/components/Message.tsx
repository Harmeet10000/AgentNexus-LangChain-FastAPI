import type { ReactNode } from "react";
import { Bubble, BubbleContent } from "../../../components/ui/bubble";
import {
  Message as ShadcnMessage,
  MessageContent,
} from "../../../components/ui/message";
import { SafeMarkdown } from "./SafeMarkdown";

export function Message({
  role,
  children,
}: {
  role: "user" | "assistant";
  children: string | ReactNode;
}) {
  const user = role === "user";
  return (
    <ShadcnMessage
      align={user ? "end" : "start"}
      aria-label={user ? "Your message" : "Agent Saul response"}
    >
      <MessageContent className="min-w-0">
        <Bubble
          align={user ? "end" : "start"}
          variant={user ? "muted" : "default"}
        >
          <BubbleContent className={user ? "bg-forest text-white" : undefined}>
            {typeof children === "string" && !user ? (
              <SafeMarkdown content={children} />
            ) : (
              children
            )}
          </BubbleContent>
        </Bubble>
      </MessageContent>
    </ShadcnMessage>
  );
}
