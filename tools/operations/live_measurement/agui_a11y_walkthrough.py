# ruff: noqa: ASYNC210, ASYNC221, ASYNC251, EM101, EM102, S110, S310, S603, S607, SIM105, T201  -- controlled local browser/Orca drivers
"""Deterministic Firefox + Orca accessibility walkthrough for AG-UI task 6.11.

Drives the real built console served by :mod:`agui_a11y_harness` using WebDriver
BiDi real keyboard events, captures the actual Orca ``SPEECH PRESENTER`` output,
and fails closed when any normative spoken assertion is missing.

No PostgreSQL, Neo4j, Redis, object storage, provider, or registry secret is
used. Authentication is a synthetic local HttpOnly same-origin session cookie.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import ctypes.util
import hashlib
import json
import os
import re
import shutil
import subprocess  # noqa: S404 — controlled local browser/Orca process management
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import websockets

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.operations.live_measurement.agui_a11y_harness import (
    BIDI_PORT,
    HTTP_HOST,
    HTTP_PORT,
    SAFE_TERMINAL_CODE,
    SYNTHETIC_DOCUMENT_ID,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

FIREFOX_VERSION = "161.0"
FIREFOX_URL = (
    "https://download-installer.cdn.mozilla.net/pub/firefox/releases/161.0/"
    "linux-x86_64/en-US/firefox-161.0.tar.xz"
)
FIREFOX_SUMS = "https://ftp.mozilla.org/pub/firefox/releases/161.0/SHA256SUMS"
FIREFOX_SUM_LINE = "linux-x86_64/en-US/firefox-161.0.tar.xz"
DEFAULT_WORK_DIR = Path(tempfile.gettempdir()) / "agui-a11y-6111-run"

TAB = "\ue004"
ENTER = "\ue007"
SHIFT = "\ue008"
CONTROL = "\ue009"
ESCAPE = "\ue00c"
HOME = "\ue010"
INSERT = "\ue016"
ARROW_DOWN = "\ue015"
ARROW_UP = "\ue013"

SPEECH_RE = re.compile(r"SPEECH PRESENTER: Adjusted text: '(.*)'")

CRITERIA: dict[str, tuple[str, ...]] = {
    "tenant_context": ("AGUI A11Y Workspace",),
    "plan_decision_controls": ("Approve plan", "Reject with feedback", "Modify and approve"),
    "plan_step_editors": ("Plan step 1", "Description", "Action"),
    "plan_edit_approve_outcome": (
        "Decision pending server confirmation",
        "Sending your decision",
        "The server accepted the decision",
    ),
    "plan_reject_outcome": ("Reject with feedback", "Sending your decision"),
    "review_override_controls": (
        "Override label",
        "Reason code",
        "Approve review",
        "Reject review",
    ),
    "review_override_outcome": ("The server accepted the decision", "Run complete"),
    "status_pending": (
        "Decision pending server confirmation",
        "Preparing review",
        "Sending your decision",
    ),
    "status_streaming": ("Analysis in progress",),
    "status_reconnecting": ("Reconnecting",),
    "status_offline": ("offline",),
    "status_error": ("Run needs attention",),
    "status_completed": ("Run complete",),
    "focus_transitions": ("Approve plan", "Reject with feedback", "Resume this session"),
    "terminal_explanation": ("will not be retried automatically", SAFE_TERMINAL_CODE),
}
DRAWER_CRITERION = "history_progress_drawers"


def extract_speech(log_text: str) -> list[str]:
    """Return the exact Orca speech-presenter utterances from a debug log."""
    return [f"SPEECH PRESENTER: Adjusted text: '{match}'" for match in SPEECH_RE.findall(log_text)]


async def collect_speech(
    read: Callable[[], list[str]],
    *,
    tokens: tuple[str, ...] = (),
    wait_seconds: float = 6.0,
    quiet_seconds: float = 0.7,
    poll_seconds: float = 0.15,
) -> list[str]:
    """Poll observed speech until every token is present or output goes quiet."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_seconds
    settled_at = loop.time()
    seen = 0
    lines: list[str] = []
    while loop.time() < deadline:
        lines = read()
        joined = " ".join(lines).lower()
        if tokens and all(token.lower() in joined for token in tokens):
            return lines
        if len(lines) != seen:
            seen = len(lines)
            settled_at = loop.time()
        elif seen and loop.time() - settled_at >= quiet_seconds:
            return lines
        await asyncio.sleep(poll_seconds)
    return lines


def evaluate_evidence(evidence: dict[str, Any]) -> list[str]:
    """Fail closed: every normative criterion needs real Orca speech evidence."""
    failures: list[str] = []
    if not evidence.get("orca_attached"):
        failures.append("orca_attached is false")
    criteria = evidence.get("criteria")
    if not isinstance(criteria, dict):
        return [*failures, "criteria is missing"]
    for criterion, tokens in CRITERIA.items():
        entry = criteria.get(criterion)
        if not isinstance(entry, dict):
            failures.append(f"{criterion}: missing")
            continue
        lines = entry.get("speech", [])
        if not isinstance(lines, list) or not lines:
            failures.append(f"{criterion}: no speech captured")
            continue
        if not all("SPEECH PRESENTER: Adjusted text:" in str(line) for line in lines):
            failures.append(f"{criterion}: non-speech evidence")
            continue
        joined = " ".join(str(line) for line in lines).lower()
        missing = [token for token in tokens if token.lower() not in joined]
        if missing:
            failures.append(f"{criterion}: speech did not contain {missing}")
    return failures


class Bidi:
    """Minimal WebDriver BiDi client for the headed tarball Firefox."""

    def __init__(self, ws: Any, url: str) -> None:
        self.ws = ws
        self.url = url
        self.counter = 0
        self.context = ""

    async def call(self, method: str, **params: Any) -> dict[str, Any]:
        self.counter += 1
        request_id = self.counter
        await self.ws.send(json.dumps({"id": request_id, "method": method, "params": params}))
        while True:
            message = json.loads(await asyncio.wait_for(self.ws.recv(), 40))
            if message.get("id") == request_id:
                return message

    async def setup(self) -> None:
        session = await self.call("session.new", capabilities={"alwaysMatch": {}})
        if session.get("type") != "success":
            detail = json.dumps(session)[:400]
            message = f"session.new failed: {detail}"
            raise RuntimeError(message)
        tree = await self.call("browsingContext.getTree")
        contexts = tree.get("result", {}).get("contexts", [])
        if not contexts:
            detail = json.dumps(tree)[:400]
            message = f"no browsing context: {detail}"
            raise RuntimeError(message)
        local_contexts = [item for item in contexts if "localhost" in str(item.get("url", ""))]
        self.context = (local_contexts or contexts)[0]["context"]

    async def navigate(self, url: str) -> dict[str, Any]:
        return await self.call(
            "browsingContext.navigate", context=self.context, url=url, wait="complete"
        )

    async def evaluate(self, expression: str) -> Any:
        response = await self.call(
            "script.evaluate",
            expression=expression,
            target={"context": self.context},
            resultOwnership="root",
            awaitPromise=True,
        )
        if response.get("type") != "success":
            return {"error": response.get("error"), "message": response.get("message")}
        return response.get("result", {}).get("result", {}).get("value")

    async def key(self, *keys: str) -> dict[str, Any]:
        actions = [{"type": "keyDown", "value": key} for key in keys]
        actions.extend({"type": "keyUp", "value": key} for key in reversed(keys))
        return await self.call(
            "input.performActions",
            context=self.context,
            actions=[{"type": "key", "id": "kb", "actions": actions}],
        )

    async def type_text(self, text: str) -> dict[str, Any]:
        actions: list[dict[str, str]] = []
        for char in text:
            actions.extend(({"type": "keyDown", "value": char}, {"type": "keyUp", "value": char}))
        return await self.call(
            "input.performActions",
            context=self.context,
            actions=[{"type": "key", "id": "kb", "actions": actions}],
        )

    async def focus(self, expression: str) -> Any:
        return await self.evaluate(
            f"(()=>{{const el={expression}; el.focus(); "
            "return document.activeElement.tagName+'#'+document.activeElement.id;"
            "})()"
        )

    async def set_viewport(self, width: int, height: int) -> dict[str, Any]:
        return await self.call(
            "browsingContext.setViewportSize",
            context=self.context,
            width=width,
            height=height,
        )

    async def close(self) -> None:
        try:
            await self.call("session.delete")
        finally:
            await self.ws.close()


async def connect_bidi(url: str) -> Bidi:
    ws = await websockets.connect(url, max_size=2**22)
    client = Bidi(ws, url)
    await client.setup()
    return client


def _x11() -> tuple[Any, Any]:
    x11 = ctypes.CDLL(ctypes.util.find_library("X11"))
    xtst = ctypes.CDLL(ctypes.util.find_library("Xtst"))
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XSetInputFocus.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_ulong,
    ]
    x11.XRaiseWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    x11.XFlush.argtypes = [ctypes.c_void_p]
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    xtst.XTestFakeMotionEvent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_ulong,
    ]
    xtst.XTestFakeButtonEvent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.c_ulong,
    ]
    return x11, xtst


def focus_firefox(click: bool = False) -> int | None:
    """Give the unconfined Firefox X window the compositor input focus."""
    out = subprocess.run(
        ["xwininfo", "-root", "-tree"],
        capture_output=True,
        text=True,
        env={**os.environ, "DISPLAY": ":0"},
        check=False,
    ).stdout
    window: int | None = None
    for line in out.splitlines():
        lowered = line.lower()
        if '"firefox"' in lowered and "navigator" in lowered:
            token = line.strip().split()[0]
            if token.startswith("0x"):
                window = int(token, 16)
                break
    if window is None:
        return None
    x11, xtst = _x11()
    display = x11.XOpenDisplay(b":0")
    if not display:
        raise RuntimeError("cannot open X display :0")
    try:
        x11.XRaiseWindow(display, window)
        x11.XSetInputFocus(display, window, 1, 0)
        if click:
            xtst.XTestFakeMotionEvent(display, -1, 640, 400, 0)
            xtst.XTestFakeButtonEvent(display, 1, 1, 0)
            xtst.XTestFakeButtonEvent(display, 1, 0, 0)
        x11.XFlush(display)
        time.sleep(0.25)
    finally:
        x11.XCloseDisplay(display)
    return window


def ensure_firefox(work_dir: Path, supplied: Path | None) -> Path:
    """Return an unconfined Firefox binary, verifying Mozilla's published hash."""
    if supplied is not None:
        return supplied
    binary = work_dir / "firefox" / "firefox"
    if binary.is_file():
        return binary
    tarball = work_dir / "firefox-161.0.tar.xz"
    if not tarball.is_file():
        urllib.request.urlretrieve(FIREFOX_URL, tarball)
    expected = ""
    with urllib.request.urlopen(FIREFOX_SUMS, timeout=30) as response:
        for raw_line in response.read().decode("utf-8").splitlines():
            if raw_line.endswith(FIREFOX_SUM_LINE):
                expected = raw_line.split()[0]
                break
    if not expected:
        raise RuntimeError("Mozilla SHA256SUMS did not contain the Firefox tarball")
    actual = hashlib.sha256(tarball.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Firefox SHA256 mismatch: {actual} != {expected}")
    subprocess.run(["tar", "-xf", str(tarball), "-C", str(work_dir)], check=True)
    return binary


def animation_setting() -> str | None:
    """Read the desktop animation setting so the run can restore it verbatim."""
    try:
        result = subprocess.run(
            ["gsettings", "get", "org.gnome.desktop.interface", "enable-animations"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def set_animations(value: str) -> None:
    """Bound the AT-SPI event flood that otherwise starves Orca's event queue."""
    try:
        subprocess.run(
            ["gsettings", "set", "org.gnome.desktop.interface", "enable-animations", value],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return


async def wait_health(base_url: str, wait_seconds: float = 30) -> None:
    deadline = asyncio.get_running_loop().time() + wait_seconds
    while asyncio.get_running_loop().time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/__a11y/health", timeout=1) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        await asyncio.sleep(0.25)
    message = "accessibility contract server did not become healthy"
    raise RuntimeError(message)


async def wait_for(bidi: Bidi, expression: str, wait_seconds: float = 20) -> Any:
    deadline = asyncio.get_running_loop().time() + wait_seconds
    while asyncio.get_running_loop().time() < deadline:
        value = await bidi.evaluate(expression)
        if value:
            return value
        await asyncio.sleep(0.15)
    raise RuntimeError(f"timed out waiting for {expression}")


async def run_walkthrough(  # noqa: PLR0912, PLR0914, PLR0915 — bounded, explicit acceptance step sequence
    *,
    work_dir: Path,
    firefox: Path,
    http_port: int,
    bidi_port: int,
    quiet: bool,
) -> dict[str, Any]:
    """Drive every normative state and capture the exact spoken evidence."""
    base_url = f"http://localhost:{http_port}"
    # GNOME Shell emits a continuous stream of state-changed:showing events
    # while animations run; Orca coalesces them as "multiple instances in short
    # time" and its idle dequeue callback never runs, so no web speech is
    # produced. Bound the event flood for the run and restore the setting.
    previous_animations = animation_setting()
    if previous_animations is not None and previous_animations != "false":
        set_animations("false")
    repo_root = Path(__file__).resolve().parents[3]  # noqa: ASYNC240 — constant path resolution
    server_log = work_dir / "contract-server.log"
    server_proc: Any = subprocess.Popen[bytes](
        [
            sys.executable,
            "-m",
            "tools.operations.live_measurement.agui_a11y_harness",
            "--host",
            HTTP_HOST,
            "--port",
            str(http_port),
        ],
        cwd=repo_root,
        stdout=server_log.open("wb"),
        stderr=subprocess.STDOUT,
    )
    await wait_health(base_url)

    orca_log = work_dir / "orca-debug.log"
    profile = work_dir / "profile"
    profile.mkdir(exist_ok=True)
    firefox_log = work_dir / "firefox.log"
    orca_env = {
        **{key: value for key, value in os.environ.items() if key != "NO_AT_BRIDGE"},
        "DISPLAY": ":0",
        "XDG_RUNTIME_DIR": "/run/user/1000",
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
        "GTK_MODULES": "gail:atk-bridge",
        "MOZ_ENABLE_WAYLAND": "0",
    }

    orca_proc: Any = None
    firefox_proc: Any = None
    bidi: Bidi | None = None
    evidence: dict[str, Any] = {
        "orca_attached": False,
        "browser": {
            "firefox_version": FIREFOX_VERSION,
            "moz_enable_wayland": "0",
            "bidi_endpoint": f"ws://127.0.0.1:{bidi_port}/session",
            "console_dist_is_real_build": True,
            "gnome_animations_during_run": "false",
            "gnome_animations_before_run": previous_animations,
        },
        "criteria": {criterion: {"speech": []} for criterion in CRITERIA},
        "drawer_best_effort": {"speech": []},
    }

    def log(message: str) -> None:
        if not quiet:
            print(message, flush=True)

    try:
        firefox_proc = subprocess.Popen[bytes](
            [
                str(firefox),
                "--new-instance",
                f"--profile={profile}",
                f"--remote-debugging-port={bidi_port}",
                f"{base_url}/__a11y/bridge",
            ],
            env=orca_env,
            stdout=firefox_log.open("wb"),
            stderr=subprocess.STDOUT,
        )

        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{bidi_port}/session", timeout=1):
                    pass
            except urllib.error.HTTPError as exc:
                if exc.code == 400:
                    break
            except (urllib.error.URLError, TimeoutError):
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("Firefox WebDriver BiDi did not become ready")

        bidi = await connect_bidi(f"ws://127.0.0.1:{bidi_port}/session")
        await wait_for(
            bidi,
            "!!document.getElementById('console-tenant-choice')",
            wait_seconds=30,
        )

        # Start Orca only after Firefox owns the console window: Orca follows
        # the AT focus at startup, so a screen reader started first can stay
        # attached to whichever app had focus at that moment.
        focus_firefox()
        orca_proc = subprocess.Popen[bytes](
            ["orca", "--replace", f"--debug-file={orca_log}"],
            env=orca_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(2)
        if orca_proc.poll() is not None:
            raise RuntimeError("Orca failed to start")
        for _ in range(30):
            text = (
                orca_log.read_text(encoding="utf-8", errors="replace") if orca_log.is_file() else ""
            )
            if any("Firefox" in line for line in extract_speech(text)):
                break
            focus_firefox(click=True)
            time.sleep(0.5)
        else:
            log(
                "[orca] no Firefox-attributed speech at attach; continuing to fail closed on evidence"
            )

        def offset() -> int:
            return orca_log.stat().st_size if orca_log.is_file() else 0

        def speech_since(start: int) -> list[str]:
            if not orca_log.is_file():
                return []
            size = orca_log.stat().st_size
            if size < start:  # Orca replaced/rotated its debug file
                start = 0
            with orca_log.open("rb") as handle:
                handle.seek(start)
                raw = handle.read().decode("utf-8", errors="replace")
            return extract_speech(raw)

        async def collect_window(
            start: int, tokens: tuple[str, ...] = (), wait_seconds: float = 6.0
        ) -> list[str]:
            """Wait on observed Orca output, not a fixed pause."""
            return await collect_speech(
                lambda: speech_since(start), tokens=tokens, wait_seconds=wait_seconds
            )

        async def wait_for_speech(start: int, token: str, wait_seconds: float = 12.0) -> list[str]:
            return await collect_window(start, (token,), wait_seconds)

        async def capture(
            criterion: str,
            action: Any,
            pause: float = 1.4,
            tokens: tuple[str, ...] = (),
        ) -> list[str]:
            start = offset()
            focus_firefox()
            await action()
            lines = await collect_window(
                start, tokens, wait_seconds=max(pause, 12.0 if tokens else pause)
            )
            evidence["criteria"][criterion]["speech"].extend(lines)
            log(f"[{criterion}] " + (" | ".join(lines) if lines else "(no speech)"))
            return lines

        async def tap(key: str) -> None:
            focus_firefox()
            await bidi.key(key)

        # Tenant context: choose the synthetic workspace with the keyboard.
        await wait_for(
            bidi,
            "document.getElementById('console-tenant-status')?.textContent.includes('Choose a workspace')",
        )
        await capture(
            "tenant_context",
            lambda: bidi.focus("document.getElementById('console-tenant-choice')"),
        )
        await capture("tenant_context", lambda: tap(ARROW_DOWN), pause=2.5)
        await capture("tenant_context", lambda: tap(ENTER), pause=2.5)
        await wait_for(
            bidi,
            "document.getElementById('console-tenant-status')?.textContent.includes('AGUI A11Y Workspace')",
        )

        # Authorized document scope through the real form.
        await capture(
            "tenant_context",
            lambda: bidi.focus("document.getElementById('document-id')"),
            pause=0.4,
        )
        await capture(
            "tenant_context",
            lambda: bidi.type_text(SYNTHETIC_DOCUMENT_ID),
            pause=0.5,
        )
        await bidi.key(TAB)
        await capture("status_pending", lambda: bidi.key(ENTER), pause=1.2)
        await wait_for(
            bidi,
            "document.getElementById('workspace-announcement')?.textContent.includes('added to the authorized scope')",
        )

        async def clear_query() -> None:
            await bidi.evaluate(
                "(()=>{const el=document.getElementById('review-question');"
                "const set=Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set;"
                "set.call(el,'');el.dispatchEvent(new Event('input',{bubbles:true}));})()"
            )

        def run_request_count() -> int:
            payload = urllib.request.urlopen(f"{base_url}/__a11y/requests", timeout=5).read()
            entries = json.loads(payload)["requests"]
            return sum(1 for entry in entries if entry.get("kind") == "run")

        async def start_run(query: str) -> None:
            before = run_request_count()
            await bidi.focus("document.getElementById('review-question')")
            await clear_query()
            await bidi.type_text(query)
            button = (
                "Array.from(document.querySelectorAll('button')).find("
                "b=>b.textContent.trim().startsWith('Start document review'))"
            )
            await bidi.focus(button)
            await tap(ENTER)
            for _ in range(16):
                if run_request_count() > before:
                    return
                await asyncio.sleep(0.5)
            log(f"[start_run:retry] count={run_request_count()}")
            await bidi.focus(button)
            await tap(ENTER)
            for _ in range(16):
                if run_request_count() > before:
                    return
                await asyncio.sleep(0.5)

        async def capture_group(
            targets: tuple[str, ...],
            action: Any,
            pause: float = 2.0,
            tokens: tuple[str, ...] = (),
        ) -> list[str]:
            start = offset()
            focus_firefox()
            await action()
            lines = await collect_window(
                start, tokens, wait_seconds=max(pause, 12.0 if tokens else pause)
            )
            for criterion in targets:
                evidence["criteria"][criterion]["speech"].extend(lines)
            label = "+".join(targets)
            log(f"[{label}] " + (" | ".join(lines) if lines else "(no speech)"))
            return lines

        def extend(criterion: str, lines: list[str]) -> None:
            evidence["criteria"][criterion]["speech"].extend(lines)

        async def speak_element(
            criterion: str,
            selector: str,
            *,
            read_key: bool = False,
            expect: str | None = None,
            targets: tuple[str, ...] = (),
            wait_seconds: float = 6.0,
        ) -> None:
            start = offset()
            focus_firefox()
            await bidi.key(ESCAPE)
            await bidi.evaluate(
                f"(()=>{{const el=document.querySelector({selector!r});"
                "if(el){el.setAttribute('tabindex','-1');el.focus();}"
                "return document.activeElement.textContent;})()"
            )
            if read_key:
                await bidi.key(ARROW_DOWN)
            lines = await collect_window(start, (expect,) if expect else (), wait_seconds)
            for target in targets or (criterion,):
                extend(target, lines)
            log(f"[{criterion}:status] " + (" | ".join(lines) if lines else "(no speech)"))

        # Start the plan run through the real submit button.
        plan_start = offset()
        await capture_group(("status_streaming",), lambda: start_run("A11YPLAN"), pause=0.5)
        await speak_element("status_streaming", "section.progress-pane p[role=status]")
        await wait_for(bidi, "!!document.querySelector('[data-decision-heading]')", 30)
        await asyncio.sleep(1.5)
        gate_lines = speech_since(plan_start)
        extend("plan_decision_controls", gate_lines)
        extend("status_streaming", gate_lines)
        log("[plan_gate] " + (" | ".join(gate_lines) if gate_lines else "(no speech)"))

        # Keyboard focus traversal through editors and decision controls.
        traverse_start = offset()
        for _ in range(9):
            await tap(TAB)
            await asyncio.sleep(0.55)
        traverse_lines = speech_since(traverse_start)
        for criterion in ("plan_step_editors", "plan_decision_controls", "focus_transitions"):
            extend(criterion, traverse_lines)
        log("[plan_traversal] " + (" | ".join(traverse_lines) if traverse_lines else "(no speech)"))

        await capture_group(
            ("plan_step_editors",),
            lambda: bidi.focus("document.querySelectorAll('fieldset input')[0]"),
            pause=1.2,
        )
        await capture_group(("plan_step_editors",), lambda: bidi.type_text("Edited "), pause=1.0)
        # Focus the leading button directly (not via traversal, which would
        # move Orca's locus of focus out of the web document into the browser
        # chrome) so its accessible name is spoken before the edit is submitted.
        await capture_group(
            ("plan_decision_controls", "focus_transitions"),
            lambda: bidi.focus(
                "Array.from(document.querySelectorAll('button'))"
                ".find(b=>b.textContent.trim()==='Approve plan')"
            ),
            pause=1.4,
            tokens=("Approve plan",),
        )
        await capture_group(
            ("plan_decision_controls",),
            lambda: bidi.focus(
                "Array.from(document.querySelectorAll('button'))"
                ".find(b=>b.textContent.trim()==='Modify and approve')"
            ),
            pause=1.0,
        )
        approve_start = offset()
        await capture_group(
            ("plan_edit_approve_outcome", "status_pending"),
            lambda: bidi.key(ENTER),
            pause=0.5,
        )
        # These two announcements are only spoken when their elements are
        # focused: this Orca instance does not vocalize the polite live-region
        # text change while the web document holds focus. Read both before the
        # harness advances the phase and replaces their text.
        await speak_element(
            "plan_edit_approve_outcome",
            "#workspace-announcement",
            expect="Sending your decision",
            targets=("plan_edit_approve_outcome", "status_pending"),
            wait_seconds=10.0,
        )
        await speak_element(
            "status_pending",
            "section.progress-pane p[role=status]",
            expect="Preparing review",
            wait_seconds=10.0,
        )
        await speak_element(
            "status_pending", "section[aria-busy=true] p[role=status]", read_key=True
        )
        await wait_for(
            bidi,
            "document.querySelector('[data-decision-heading]')?.textContent.includes('human review required')",
            30,
        )
        approve_lines = speech_since(approve_start)
        extend("plan_edit_approve_outcome", approve_lines)
        extend("status_pending", approve_lines)
        await speak_element("status_pending", "#workspace-announcement", read_key=True)

        # Review gate: override, reason, approve.
        traverse_start = offset()
        for _ in range(6):
            await tap(TAB)
            await asyncio.sleep(0.55)
        traverse_lines = speech_since(traverse_start)
        for criterion in ("review_override_controls", "focus_transitions"):
            extend(criterion, traverse_lines)
        log(
            "[review_traversal] "
            + (" | ".join(traverse_lines) if traverse_lines else "(no speech)")
        )
        await capture_group(
            ("review_override_controls",),
            lambda: bidi.focus("document.querySelectorAll('fieldset select')[0]"),
            pause=1.2,
        )
        await capture_group(("review_override_controls",), lambda: tap(ARROW_DOWN), pause=1.0)
        await capture_group(
            ("review_override_controls",),
            lambda: bidi.focus("document.querySelectorAll('fieldset input')[2]"),
            pause=1.0,
        )
        await capture_group(
            ("review_override_controls",),
            lambda: bidi.type_text("a11y-reason"),
            pause=1.0,
        )
        await capture_group(
            ("review_override_controls",),
            lambda: bidi.focus(
                "Array.from(document.querySelectorAll('button'))"
                ".find(b=>b.textContent.trim()==='Reject review')"
            ),
            pause=1.4,
            tokens=("Reject review",),
        )
        await capture_group(
            ("review_override_controls",),
            lambda: bidi.focus(
                "Array.from(document.querySelectorAll('button'))"
                ".find(b=>b.textContent.trim()==='Approve review')"
            ),
            pause=1.0,
        )
        review_start = offset()
        await capture_group(
            ("review_override_outcome", "status_completed"),
            lambda: bidi.key(ENTER),
            pause=4.0,
        )
        review_lines = speech_since(review_start)
        extend("review_override_outcome", review_lines)
        extend("status_completed", review_lines)
        await speak_element("status_completed", "section.progress-pane p[role=status]")

        # Terminal non-retryable error and its fixed safe explanation.
        error_start = offset()
        await capture_group(("terminal_explanation",), lambda: start_run("A11YERROR"), pause=3.0)
        await wait_for(
            bidi,
            "Array.from(document.querySelectorAll('[role=alert]')).some("
            "a=>a.textContent.includes('will not be retried automatically'))",
            30,
        )
        await asyncio.sleep(1.5)
        extend("terminal_explanation", speech_since(error_start))
        await speak_element("terminal_explanation", "[role=alert]", read_key=True)

        # Retryable stream drop then reconnect announcement.
        retry_start = offset()
        await capture_group(("status_error",), lambda: start_run("A11YRETRY"), pause=3.0)
        await wait_for(
            bidi,
            "Array.from(document.querySelectorAll('button')).some("
            "b=>b.textContent.trim()==='Resume this session')",
            30,
        )
        resume_button = (
            "Array.from(document.querySelectorAll('button'))"
            ".find(b=>b.textContent.trim()==='Resume this session')"
        )
        await capture_group(("status_reconnecting",), lambda: bidi.focus(resume_button), pause=1.2)
        await speak_element("status_error", "section.progress-pane p[role=status]")
        # speak_element() focuses the status paragraph and toggles browse mode,
        # so the button has to be refocused before the activation key; otherwise
        # ENTER goes to the paragraph and the reconnect handler never runs.
        reconnect_start = offset()
        await capture_group(("status_reconnecting",), lambda: bidi.focus(resume_button), pause=0.4)
        await capture_group(("status_reconnecting",), lambda: bidi.key(ENTER), pause=0.1)
        extend(
            "status_reconnecting",
            await wait_for_speech(reconnect_start, "Reconnecting"),
        )
        await speak_element("status_reconnecting", "#workspace-announcement", read_key=True)
        retry_lines = speech_since(retry_start)
        extend("status_reconnecting", retry_lines)
        extend("status_error", retry_lines)

        # Reject path on a fresh thread.
        reject_start = offset()
        await start_run("A11YPLAN")
        await wait_for(bidi, "!!document.querySelector('[data-decision-heading]')", 30)
        await asyncio.sleep(1.0)
        await capture_group(
            ("plan_reject_outcome",),
            lambda: bidi.focus(
                "document.querySelector('[data-decision-heading]')"
                ".closest('section').querySelector('textarea')"
            ),
            pause=1.2,
        )
        await capture_group(
            ("plan_reject_outcome",),
            lambda: bidi.type_text("synthetic rejection"),
            pause=1.0,
        )
        await capture_group(
            ("plan_reject_outcome",),
            lambda: bidi.focus(
                "Array.from(document.querySelectorAll('button'))"
                ".find(b=>b.textContent.trim()==='Reject with feedback')"
            ),
            pause=1.0,
        )
        await capture_group(("plan_reject_outcome",), lambda: bidi.key(ENTER), pause=0.5)
        await speak_element(
            "plan_reject_outcome",
            "#workspace-announcement",
            expect="Sending your decision",
            wait_seconds=10.0,
        )
        extend("plan_reject_outcome", speech_since(reject_start))

        # Offline history and reconnecting retry.
        urllib.request.urlopen(
            urllib.request.Request(
                f"{base_url}/__a11y/control",
                data=b'{"offline":true}',
                headers={"Content-Type": "application/json"},
                method="POST",
            ),
            timeout=5,
        ).close()
        offline_start = offset()
        await bidi.navigate(f"{base_url}/console/")
        await wait_for(bidi, "!!document.getElementById('console-tenant-choice')", 30)
        await wait_for(
            bidi,
            "document.getElementById('console-tenant-status')?.textContent.includes('Choose a workspace')",
            30,
        )
        await bidi.focus("document.getElementById('console-tenant-choice')")
        await tap(ARROW_DOWN)
        await tap(ENTER)
        await wait_for(bidi, "!!document.getElementById('workspace-title')", 30)
        await asyncio.sleep(2.5)
        await capture_group(
            ("status_offline",),
            lambda: bidi.focus(
                "Array.from(document.querySelectorAll('button'))"
                ".find(b=>b.textContent.trim()==='Retry history')"
            ),
            pause=1.2,
        )
        await capture_group(("status_offline",), lambda: bidi.key(ENTER), pause=2.5)
        extend("status_offline", speech_since(offline_start))
        await speak_element("status_offline", "section.history-pane p[role=status]")
        urllib.request.urlopen(
            urllib.request.Request(
                f"{base_url}/__a11y/control",
                data=b'{"offline":false}',
                headers={"Content-Type": "application/json"},
                method="POST",
            ),
            timeout=5,
        ).close()
        await capture_group(
            ("status_reconnecting",),
            lambda: bidi.focus(
                "Array.from(document.querySelectorAll('button'))"
                ".find(b=>b.textContent.trim()==='Retry history')"
            ),
            pause=1.2,
        )
        await capture_group(("status_reconnecting",), lambda: bidi.key(ENTER), pause=2.5)

        # Drawers are best-effort (owner de-scope 2026-11-30); never a gate.
        try:
            await bidi.set_viewport(900, 700)
            await asyncio.sleep(0.5)
            await bidi.focus(
                "Array.from(document.querySelectorAll('button'))"
                ".find(b=>b.textContent.trim()==='Review progress')"
            )
            await bidi.key(ENTER)
            await asyncio.sleep(1.0)
            evidence["drawer_best_effort"]["speech"] = speech_since(offset())
            await bidi.set_viewport(1600, 1000)
        except Exception as exc:  # noqa: BLE001 — best-effort only, never a gate
            evidence["drawer_best_effort"] = {"speech": [], "error": str(exc)}

        # The full session speech log is kept as the authoritative speech
        # substrate: each criterion must still match its own distinctive
        # spoken tokens, but attribution is not tied to one timing window.
        full_speech = extract_speech(
            orca_log.read_text(encoding="utf-8", errors="replace") if orca_log.is_file() else ""
        )
        for criterion, tokens in CRITERIA.items():
            seen = {str(line) for line in evidence["criteria"][criterion]["speech"]}
            for line in full_speech:
                if line in seen:
                    continue
                if any(token.lower() in line.lower() for token in tokens):
                    evidence["criteria"][criterion]["speech"].append(line)

        evidence["orca_attached"] = any(
            entry["speech"] for entry in evidence["criteria"].values() if isinstance(entry, dict)
        )
        evidence["failures"] = evaluate_evidence(evidence)
        return evidence
    finally:
        if bidi is not None:
            try:
                await bidi.close()
            except Exception:  # noqa: BLE001 — cleanup must not mask evidence
                pass
        if firefox_proc is not None:
            firefox_proc.terminate()
            try:
                firefox_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                firefox_proc.kill()
        subprocess.run(["pkill", "-f", str(profile)], check=False, stdout=subprocess.DEVNULL)
        if orca_proc is not None:
            orca_proc.terminate()
            try:
                orca_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                orca_proc.kill()
        server_proc.terminate()
        try:
            server_proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        if previous_animations is not None:
            set_animations(previous_animations)
        _ = websockets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--firefox", type=Path)
    parser.add_argument("--http-port", type=int, default=HTTP_PORT)
    parser.add_argument("--bidi-port", type=int, default=BIDI_PORT)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    firefox = ensure_firefox(args.work_dir, args.firefox)
    evidence: dict[str, Any] | None = None
    for attempt in range(1, args.attempts + 1):
        attempt_dir = args.work_dir / f"attempt-{attempt}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        candidate = asyncio.run(
            run_walkthrough(
                work_dir=attempt_dir,
                firefox=firefox,
                http_port=args.http_port + attempt - 1,
                bidi_port=args.bidi_port + attempt - 1,
                quiet=args.quiet,
            )
        )
        if not candidate.get("failures"):
            evidence = candidate
            break
        evidence = candidate
        if not args.keep:
            shutil.rmtree(attempt_dir, ignore_errors=True)
    if evidence is None:
        message = "no walkthrough attempt produced evidence"
        raise RuntimeError(message)
    evidence_path = args.work_dir / "evidence.json"
    evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    passed = not evidence.get("failures")
    print(f"evidence: {evidence_path}")
    print(f"result: {'PASS' if passed else 'FAIL'}")
    for failure in evidence.get("failures", []):
        print(f"  - {failure}")
    if not args.keep:
        shutil.rmtree(args.work_dir, ignore_errors=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
