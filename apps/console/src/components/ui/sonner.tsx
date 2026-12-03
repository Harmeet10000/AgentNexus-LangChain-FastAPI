import { useSyncExternalStore } from "react";
import { Toaster as SonnerToaster } from "sonner";

type ConsoleTheme = "dark" | "light" | "system";

function getConsoleTheme(): ConsoleTheme {
  const theme = document.documentElement.dataset["theme"];
  return theme === "dark" || theme === "light" ? theme : "system";
}

function subscribeToConsoleTheme(onChange: () => void) {
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });
  return () => observer.disconnect();
}

function getServerConsoleTheme(): ConsoleTheme {
  return "system";
}

export function Toaster() {
  const theme = useSyncExternalStore(
    subscribeToConsoleTheme,
    getConsoleTheme,
    getServerConsoleTheme,
  );

  return (
    <SonnerToaster
      closeButton
      duration={5_000}
      position="top-right"
      theme={theme}
      visibleToasts={4}
    />
  );
}
