import type { ComponentProps } from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { twMerge } from "tailwind-merge";

// Adapted from https://github.com/shadcn-ui/ui/blob/main/apps/v4/registry/new-york-v4/ui/bubble.tsx.
// The available variants map to the console's existing forest/ink tokens.
const bubbleVariants = cva(
  "group/bubble relative flex w-fit max-w-[92%] min-w-0 flex-col gap-1 md:max-w-[82%] data-[align=end]:self-end",
  {
    variants: {
      variant: {
        default:
          "*:data-[slot=bubble-content]:bg-white *:data-[slot=bubble-content]:text-ink",
        muted:
          "*:data-[slot=bubble-content]:bg-[#e8eeea] *:data-[slot=bubble-content]:text-ink",
      },
    },
    defaultVariants: { variant: "default" },
  },
);

export function Bubble({
  align = "start",
  variant = "default",
  className,
  ...props
}: ComponentProps<"div"> &
  VariantProps<typeof bubbleVariants> & { align?: "start" | "end" }) {
  return (
    <div
      data-slot="bubble"
      data-align={align}
      data-variant={variant}
      className={twMerge(
        bubbleVariants({ variant }),
        align === "end" ? "rounded-br-md" : "rounded-bl-md",
        className,
      )}
      {...props}
    />
  );
}

export function BubbleContent({ className, ...props }: ComponentProps<"div">) {
  return (
    <div
      data-slot="bubble-content"
      className={twMerge(
        "w-fit max-w-full min-w-0 overflow-hidden whitespace-pre-wrap break-words rounded-2xl border border-transparent px-4 py-3 leading-7",
        className,
      )}
      {...props}
    />
  );
}
