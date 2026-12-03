import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { clsx } from "clsx";
import { twMerge } from "tailwind-merge";
import type { ComponentProps } from "react";

// Adapted from the local production template's shadcn New York primitive.
const buttonVariants = cva("ws-button", {
  variants: {
    variant: {
      default: "ws-button-primary",
      outline: "ws-button-outline",
      ghost: "ws-button-ghost",
      destructive: "ws-button-danger",
    },
    size: { default: "ws-button-normal", sm: "ws-button-small" },
  },
  defaultVariants: { variant: "default", size: "default" },
});

export function Button({
  asChild,
  className,
  variant,
  size,
  ...props
}: ComponentProps<"button"> &
  VariantProps<typeof buttonVariants> & { asChild?: boolean }) {
  const Component = asChild ? Slot : "button";
  return (
    <Component
      data-slot="button"
      className={twMerge(clsx(buttonVariants({ variant, size }), className))}
      {...props}
    />
  );
}
