import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import FeedbackApp from "./FeedbackApp";
import { RunProvider } from "./RunProvider";
import { TenantIdentityProvider, TenantSelector } from "./TenantSelector";
import "./styles.css";

const isFeedbackRoute =
  window.location.pathname.replace(/\/$/, "") === "/console/retrieval-feedback";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <TenantIdentityProvider>
      <TenantSelector />
      {isFeedbackRoute ? (
        <FeedbackApp />
      ) : (
        <RunProvider>
          <App />
        </RunProvider>
      )}
    </TenantIdentityProvider>
  </StrictMode>,
);
