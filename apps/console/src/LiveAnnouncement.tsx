type LiveAnnouncementProps = {
  message: string;
  urgency?: "polite" | "assertive";
};

export function LiveAnnouncement({
  message,
  urgency = "polite",
}: LiveAnnouncementProps): React.JSX.Element {
  const role = urgency === "assertive" ? "alert" : "status";

  return (
    <p
      role={role}
      aria-live={urgency}
      aria-atomic="true"
      aria-relevant="additions text"
      aria-busy="false"
      className="sr-only"
    >
      {message}
    </p>
  );
}

export function TerminalRunError({
  message,
}: {
  message: string;
}): React.JSX.Element {
  return (
    <>
      <LiveAnnouncement message={message} urgency="assertive" />
      {message && (
        <p
          aria-live="off"
          className="mb-3 rounded-lg border border-red-300 bg-red-50 p-3 text-sm"
        >
          {message}
        </p>
      )}
    </>
  );
}
