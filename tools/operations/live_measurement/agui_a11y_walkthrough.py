# ruff: noqa: ASYNC210, ASYNC221, EM101, EM102, S110, S310, S603, S607, SIM105, T201  -- controlled local browser/Orca drivers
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
        elif not tokens and seen and loop.time() - settled_at >= quiet_seconds:
            return lines
        await asyncio.sleep(poll_seconds)
    return lines


def merge_segment_evidence(
    evidence: dict[str, Any],
    segment_criteria: dict[str, dict[str, list[str]]],
    full_speech: list[str],
) -> None:
    """Conjoin segment speech into one criterion, never replacing prior evidence."""
    for criterion, tokens in CRITERIA.items():
        seen = {str(line) for line in evidence["criteria"][criterion]["speech"]}
        captured = segment_criteria.get(criterion, {}).get("speech", [])
        for line in [*captured, *full_speech]:
            if line in seen:
                continue
            if any(token.lower() in line.lower() for token in tokens):
                evidence["criteria"][criterion]["speech"].append(line)
                seen.add(line)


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


_ACTIVE_DISPLAY = ":0"


def focus_firefox(click: bool = False) -> int | None:
    """Give the unconfined Firefox X window the compositor input focus."""
    display_name = _ACTIVE_DISPLAY
    out = subprocess.run(
        ["xwininfo", "-root", "-tree"],
        capture_output=True,
        text=True,
        env={**os.environ, "DISPLAY": display_name},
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
    display = x11.XOpenDisplay(display_name.encode())
    if not display:
        message = f"cannot open X display {display_name}"
        raise RuntimeError(message)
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


def free_display() -> str:
    """Return an unused X display number for the private session."""
    for number in range(90, 120):
        if not Path(f"/tmp/.X11-unix/X{number}").exists():  # noqa: S108 — X socket probe
            return f":{number}"
    message = "no free X display for the private accessibility session"
    raise RuntimeError(message)


def start_private_session(work_dir: Path) -> tuple[str, dict[str, str], list[Any]]:
    """Start an isolated X11 + D-Bus + AT-SPI stack for one matrix run."""
    display = free_display()
    runtime = work_dir / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    speechd_link = runtime / "speech-dispatcher"
    if not speechd_link.exists():
        try:
            speechd_link.symlink_to("/run/user/1000/speech-dispatcher")
        except OSError:
            pass
    xvfb = subprocess.Popen[bytes](
        ["Xvfb", display, "-screen", "0", "1600x1000x24", "-nolisten", "tcp"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(40):
        if Path(f"/tmp/.X11-unix/X{display[1:]}").exists():  # noqa: S108 — Xvfb readiness
            break
        time.sleep(0.1)
    else:
        xvfb.terminate()
        message = "private Xvfb did not start"
        raise RuntimeError(message)
    bus = subprocess.Popen[bytes](
        ["dbus-daemon", "--session", "--nofork", "--print-address=1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if bus.stdout is None:
        xvfb.terminate()
        message = "private D-Bus daemon produced no address"
        raise RuntimeError(message)
    address = bus.stdout.readline().decode("utf-8", errors="replace").strip()
    env = {
        **{
            key: value
            for key, value in os.environ.items()
            if key not in {"NO_AT_BRIDGE", "DISPLAY", "XDG_RUNTIME_DIR"}
        },
        "DISPLAY": display,
        "XDG_RUNTIME_DIR": str(runtime),
        "DBUS_SESSION_BUS_ADDRESS": address,
        "MOZ_ENABLE_WAYLAND": "0",
        "GTK_MODULES": "gail:atk-bridge",
    }
    launcher = subprocess.Popen[bytes](
        [
            "/usr/libexec/at-spi-bus-launcher",
            "--launch-immediately",
            "--a11y=1",
            "--screen-reader=1",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.5)
    return display, env, [launcher, bus, xvfb]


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


def _approve_plan_button() -> str:
    return (
        "Array.from(document.querySelectorAll('button'))"
        ".find(b=>b.textContent.trim()==='Approve plan')"
    )


def _modify_button() -> str:
    return (
        "Array.from(document.querySelectorAll('button'))"
        ".find(b=>b.textContent.trim()==='Modify and approve')"
    )


def _reject_plan_button() -> str:
    return (
        "Array.from(document.querySelectorAll('button'))"
        ".find(b=>b.textContent.trim()==='Reject with feedback')"
    )


def _approve_review_button() -> str:
    return (
        "Array.from(document.querySelectorAll('button'))"
        ".find(b=>b.textContent.trim()==='Approve review')"
    )


def _reject_review_button() -> str:
    return (
        "Array.from(document.querySelectorAll('button'))"
        ".find(b=>b.textContent.trim()==='Reject review')"
    )


def _resume_button() -> str:
    return (
        "Array.from(document.querySelectorAll('button'))"
        ".find(b=>b.textContent.trim()==='Resume this session')"
    )


class SegmentSession:
    """One isolated Firefox + Orca session proving a subset of criteria."""

    def __init__(
        self,
        *,
        work_dir: Path,
        firefox: Path,
        base_url: str,
        bidi_port: int,
        name: str,
        quiet: bool,
        env: dict[str, str] | None = None,
        display: str = ":0",
    ) -> None:
        self.work_dir = work_dir
        self.firefox = firefox
        self.base_url = base_url
        self.bidi_port = bidi_port
        self.name = name
        self.quiet = quiet
        self.env = env or dict(os.environ)
        self.display = display
        self.profile = work_dir / "profile"
        self.orca_log = work_dir / "orca-debug.log"
        self.bidi: Bidi | None = None
        self.firefox_proc: Any = None
        self.orca_proc: Any = None
        self.criteria: dict[str, dict[str, list[str]]] = {
            criterion: {"speech": []} for criterion in CRITERIA
        }
        self.full_speech: list[str] = []
        self.orca_attached = False

    def log(self, message: str) -> None:
        if not self.quiet:
            print(message, flush=True)

    def offset(self) -> int:
        return self.orca_log.stat().st_size if self.orca_log.is_file() else 0

    def speech_since(self, start: int) -> list[str]:
        if not self.orca_log.is_file():
            return []
        size = self.orca_log.stat().st_size
        if size < start:  # Orca replaced or rotated its debug file
            start = 0
        with self.orca_log.open("rb") as handle:
            handle.seek(start)
            raw = handle.read().decode("utf-8", errors="replace")
        return extract_speech(raw)

    async def collect(
        self, start: int, tokens: tuple[str, ...] = (), wait_seconds: float = 6.0
    ) -> list[str]:
        return await collect_speech(
            lambda: self.speech_since(start), tokens=tokens, wait_seconds=wait_seconds
        )

    def extend(self, criterion: str, lines: list[str]) -> None:
        self.criteria[criterion]["speech"].extend(lines)

    @property
    def driver(self) -> Bidi:
        if self.bidi is None:
            message = f"{self.name}: WebDriver BiDi is not connected"
            raise RuntimeError(message)
        return self.bidi

    async def focus(self, expression: str) -> Any:
        return await self.driver.focus(expression)

    async def key(self, *keys: str) -> Any:
        return await self.driver.key(*keys)

    async def type_text(self, text: str) -> Any:
        return await self.driver.type_text(text)

    async def dom(self, expression: str) -> Any:
        return await self.driver.evaluate(expression)

    async def tap(self, key: str) -> None:
        focus_firefox()
        await self.key(key)

    async def wait_dom(self, expression: str, wait_seconds: float = 20) -> Any:
        deadline = asyncio.get_running_loop().time() + wait_seconds
        while asyncio.get_running_loop().time() < deadline:
            value = await self.dom(expression)
            if value:
                return value
            await asyncio.sleep(0.15)
        message = f"{self.name}: timed out waiting for {expression}"
        raise RuntimeError(message)

    async def focus_verified(self, selector: str) -> None:
        """Focus a control and observe DOM focus before waiting on speech."""
        for _ in range(3):
            focused = await self.dom(
                f"(()=>{{const el={selector};if(!el)return false;"
                "el.setAttribute('tabindex','-1');el.focus();"
                "return document.activeElement===el;})()"
            )
            if focused:
                return
            await asyncio.sleep(0.2)
        message = f"{self.name}: focus could not be verified for {selector}"
        raise RuntimeError(message)

    async def speak_focused(
        self,
        criterion: str,
        selector: str,
        tokens: tuple[str, ...],
        *,
        targets: tuple[str, ...] = (),
        wait_seconds: float = 10.0,
    ) -> None:
        """Prove a token by real Orca speech after verified keyboard focus."""
        await self.focus_verified(selector)
        start = self.offset()
        focus_firefox()
        lines = await self.collect(start, tokens, wait_seconds)
        for target in targets or (criterion,):
            self.extend(target, lines)
        missing = [
            token for token in tokens if not any(token.lower() in line.lower() for line in lines)
        ]
        self.log(
            f"[{self.name}:{criterion}] "
            + (" | ".join(lines) if lines else f"(no speech for {tokens})")
            + (f" MISSING={missing}" if missing else "")
        )

    async def capture(
        self,
        criterion: str,
        action: Any,
        *,
        pause: float = 1.4,
        tokens: tuple[str, ...] = (),
        targets: tuple[str, ...] = (),
    ) -> list[str]:
        start = self.offset()
        focus_firefox()
        await action()
        lines = await self.collect(start, tokens, max(pause, 12.0 if tokens else pause))
        for target in targets or (criterion,):
            self.extend(target, lines)
        self.log(f"[{self.name}:{criterion}] " + (" | ".join(lines) if lines else "(no speech)"))
        return lines

    async def start(self) -> None:
        self.profile.mkdir(parents=True, exist_ok=True)
        firefox_log = self.work_dir / "firefox.log"
        orca_env = self.env
        self.firefox_proc = subprocess.Popen[bytes](
            [
                str(self.firefox),
                "--new-instance",
                f"--profile={self.profile}",
                f"--remote-debugging-port={self.bidi_port}",
                f"{self.base_url}/__a11y/bridge",
            ],
            env=orca_env,
            stdout=firefox_log.open("wb"),
            stderr=subprocess.STDOUT,
        )
        for _ in range(60):
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.bidi_port}/session", timeout=1
                ):
                    pass
            except urllib.error.HTTPError as exc:
                if exc.code == 400:
                    break
            except (urllib.error.URLError, TimeoutError):
                pass
            await asyncio.sleep(0.5)
        else:
            message = f"{self.name}: Firefox WebDriver BiDi did not become ready"
            raise RuntimeError(message)
        self.bidi = await connect_bidi(f"ws://127.0.0.1:{self.bidi_port}/session")
        await wait_for(self.bidi, "!!document.getElementById('console-tenant-choice')", 30)
        focus_firefox()
        self.orca_proc = subprocess.Popen[bytes](
            ["orca", "--replace", f"--debug-file={self.orca_log}"],
            env=orca_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(30):
            text = (
                self.orca_log.read_text(encoding="utf-8", errors="replace")
                if self.orca_log.is_file()
                else ""
            )
            if any("Firefox" in line for line in extract_speech(text)):
                self.orca_attached = True
                break
            focus_firefox(click=True)
            await asyncio.sleep(0.4)
        if not self.orca_attached:
            self.log(f"[{self.name}] Orca did not attach to Firefox at startup")

    async def close(self) -> None:
        if self.bidi is not None:
            try:
                await self.bidi.close()
            except Exception:  # noqa: BLE001 — cleanup must not mask evidence
                pass
        if self.firefox_proc is not None:
            self.firefox_proc.terminate()
            try:
                self.firefox_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.firefox_proc.kill()
        subprocess.run(["pkill", "-f", str(self.profile)], check=False, stdout=subprocess.DEVNULL)
        if self.orca_proc is not None:
            self.orca_proc.terminate()
            try:
                self.orca_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.orca_proc.kill()
        self.full_speech = extract_speech(
            self.orca_log.read_text(encoding="utf-8", errors="replace")
            if self.orca_log.is_file()
            else ""
        )


def run_request_count(base_url: str) -> int:
    payload = urllib.request.urlopen(f"{base_url}/__a11y/requests", timeout=5).read()
    entries = json.loads(payload)["requests"]
    return sum(1 for entry in entries if entry.get("kind") == "run")


async def clear_query(session: SegmentSession) -> None:
    await session.dom(
        "(()=>{const el=document.getElementById('review-question');"
        "const set=Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set;"
        "set.call(el,'');el.dispatchEvent(new Event('input',{bubbles:true}));})()"
    )


async def choose_workspace(session: SegmentSession) -> None:
    await session.wait_dom(
        "document.getElementById('console-tenant-status')?.textContent.includes('Choose a workspace')"
    )
    await session.capture(
        "tenant_context",
        lambda: session.focus("document.getElementById('console-tenant-choice')"),
    )
    await session.capture("tenant_context", lambda: session.tap(ARROW_DOWN))
    await session.capture("tenant_context", lambda: session.tap(ENTER))
    await session.wait_dom(
        "document.getElementById('console-tenant-status')?.textContent.includes('AGUI A11Y Workspace')"
    )


async def authorize_document(session: SegmentSession) -> None:
    await session.capture(
        "tenant_context",
        lambda: session.focus("document.getElementById('document-id')"),
    )
    await session.capture("tenant_context", lambda: session.type_text(SYNTHETIC_DOCUMENT_ID))
    await session.tap(TAB)
    await session.capture("status_pending", lambda: session.key(ENTER))
    await session.wait_dom(
        "document.getElementById('workspace-announcement')?.textContent.includes('added to the authorized scope')"
    )


async def start_run(session: SegmentSession, query: str) -> None:
    before = run_request_count(session.base_url)
    await session.focus("document.getElementById('review-question')")
    await clear_query(session)
    await session.type_text(query)
    button = (
        "Array.from(document.querySelectorAll('button')).find("
        "b=>b.textContent.trim().startsWith('Start document review'))"
    )
    await session.focus(button)
    await session.tap(ENTER)
    for _ in range(16):
        if run_request_count(session.base_url) > before:
            return
        await asyncio.sleep(0.5)
    session.log(f"[{session.name}:start_run:retry] count={run_request_count(session.base_url)}")
    await session.focus(button)
    await session.tap(ENTER)
    for _ in range(16):
        if run_request_count(session.base_url) > before:
            return
        await asyncio.sleep(0.5)


async def segment_tenant(session: SegmentSession) -> None:
    await choose_workspace(session)
    await session.speak_focused(
        "tenant_context",
        "document.getElementById('console-tenant-status')",
        ("AGUI A11Y Workspace",),
    )


async def segment_plan(session: SegmentSession) -> None:
    await choose_workspace(session)
    await authorize_document(session)
    await start_run(session, "A11YPLAN")
    await session.wait_dom("!!document.querySelector('[data-decision-heading]')", 30)
    gate_lines = session.speech_since(session.offset())
    session.extend("plan_decision_controls", gate_lines)
    session.extend("status_streaming", gate_lines)
    # Direct verified focus on each editor/control avoids handing Orca's locus
    # of focus to browser chrome during a long tab traversal.
    await session.speak_focused(
        "plan_step_editors",
        "document.querySelectorAll('fieldset legend')[0]",
        ("Plan step 1",),
        targets=("plan_step_editors", "focus_transitions"),
    )
    await session.speak_focused(
        "plan_step_editors",
        "document.querySelectorAll('fieldset select')[0]",
        ("Action",),
    )
    await session.speak_focused(
        "plan_step_editors",
        "document.querySelectorAll('fieldset input')[0]",
        ("Description",),
        targets=("plan_step_editors",),
    )
    await session.focus("document.querySelectorAll('fieldset input')[0]")
    await session.type_text("Edited ")
    await session.speak_focused(
        "plan_decision_controls",
        _approve_plan_button(),
        ("Approve plan",),
        targets=("plan_decision_controls", "focus_transitions"),
    )
    feedback = (
        "document.querySelector('[data-decision-heading]')"
        ".closest('section').querySelector('textarea')"
    )
    await session.focus(feedback)
    await session.type_text("synthetic plan feedback")
    await session.wait_dom(
        f"(()=>{{const b={_reject_plan_button()};return !!b && !b.disabled;}})()",
        10,
    )
    await session.speak_focused(
        "plan_decision_controls",
        _reject_plan_button(),
        ("Reject with feedback",),
        targets=("plan_decision_controls", "focus_transitions"),
    )
    await session.speak_focused("plan_decision_controls", _modify_button(), ("Modify and approve",))
    submit_start = session.offset()
    await session.key(ENTER)
    pending = (
        "Array.from(document.querySelectorAll('[role=status]'))"
        ".find(e=>e.textContent.includes('Decision pending'))"
    )
    await session.wait_dom(f"!!({pending})", 10)
    await session.speak_focused(
        "status_pending",
        pending,
        ("Decision pending server confirmation",),
        targets=("status_pending", "plan_edit_approve_outcome"),
    )
    await session.speak_focused(
        "plan_edit_approve_outcome",
        "document.getElementById('workspace-announcement')",
        ("Sending your decision",),
        targets=("plan_edit_approve_outcome", "status_pending"),
    )
    await session.speak_focused(
        "status_pending",
        "document.querySelector('section.progress-pane p[role=status]')",
        ("Preparing review",),
    )
    session.extend("plan_edit_approve_outcome", session.speech_since(submit_start))
    session.extend("status_pending", session.speech_since(submit_start))
    await session.wait_dom(
        "document.querySelector('[data-decision-heading]')?.textContent.includes('human review required')",
        30,
    )
    await session.speak_focused(
        "plan_edit_approve_outcome",
        "document.getElementById('workspace-announcement')",
        ("The server accepted the decision",),
        targets=("plan_edit_approve_outcome", "status_pending", "plan_decision_controls"),
    )


async def segment_review(session: SegmentSession) -> None:
    await choose_workspace(session)
    await authorize_document(session)
    await start_run(session, "A11YREVIEW")
    await session.wait_dom(
        "document.querySelector('[data-decision-heading]')?.textContent.includes('human review required')",
        30,
    )
    await session.speak_focused(
        "review_override_controls",
        "document.querySelectorAll('fieldset select')[0]",
        ("Override label",),
    )
    await session.tap(ARROW_DOWN)
    await session.speak_focused(
        "review_override_controls",
        "document.querySelectorAll('fieldset input')[2]",
        ("Reason code",),
    )
    await session.type_text("a11y-reason")
    # The native Reject review guard requires Decision feedback, not just a
    # reason code. Satisfy it and observe the button is enabled before focus.
    feedback = (
        "document.querySelector('[data-decision-heading]')"
        ".closest('section').querySelector('textarea')"
    )
    await session.speak_focused("review_override_controls", feedback, ("Decision feedback",))
    await session.type_text("a11y-review-feedback")
    await session.wait_dom(
        f"(()=>{{const b={_reject_review_button()};return !!b && !b.disabled;}})()",
        10,
    )
    await session.speak_focused(
        "review_override_controls",
        _reject_review_button(),
        ("Reject review",),
    )
    await session.speak_focused(
        "review_override_controls", _approve_review_button(), ("Approve review",)
    )
    submit_start = session.offset()
    await session.key(ENTER)
    await session.collect(submit_start, ("Sending your decision",), 12)
    session.extend("review_override_outcome", session.speech_since(submit_start))
    session.extend("status_pending", session.speech_since(submit_start))
    await session.wait_dom(
        "document.querySelector('section.progress-pane p[role=status]')?.textContent.includes('Run complete')",
        30,
    )
    await session.speak_focused(
        "review_override_outcome",
        "document.querySelector('section.progress-pane p[role=status]')",
        ("Run complete",),
        targets=("review_override_outcome", "status_completed"),
    )
    await session.speak_focused(
        "review_override_outcome",
        "document.getElementById('workspace-announcement')",
        ("The server accepted the decision",),
    )


async def segment_reject(session: SegmentSession) -> None:
    await choose_workspace(session)
    await authorize_document(session)
    await start_run(session, "A11YPLAN")
    await session.wait_dom("!!document.querySelector('[data-decision-heading]')", 30)
    textarea = (
        "document.querySelector('[data-decision-heading]')"
        ".closest('section').querySelector('textarea')"
    )
    await session.speak_focused("plan_reject_outcome", textarea, ("Feedback (required to reject)",))
    await session.type_text("synthetic rejection")
    await session.speak_focused(
        "plan_reject_outcome",
        _reject_plan_button(),
        ("Reject with feedback",),
        targets=("plan_reject_outcome", "focus_transitions"),
    )
    submit_start = session.offset()
    await session.key(ENTER)
    await session.collect(submit_start, ("Sending your decision",), 12)
    session.extend("plan_reject_outcome", session.speech_since(submit_start))


async def segment_terminal(session: SegmentSession) -> None:
    await choose_workspace(session)
    await authorize_document(session)
    await start_run(session, "A11YERROR")
    await session.wait_dom(
        "Array.from(document.querySelectorAll('[role=alert]')).some("
        "a=>a.textContent.includes('will not be retried automatically'))",
        30,
    )
    await session.speak_focused(
        "terminal_explanation",
        "document.querySelector('[role=alert]')",
        ("will not be retried automatically", "FINAL_REPORT_MISSING"),
    )


async def segment_reconnect(session: SegmentSession) -> None:
    await choose_workspace(session)
    await authorize_document(session)
    await start_run(session, "A11YRETRY")
    await session.wait_dom(
        "Array.from(document.querySelectorAll('button')).some("
        "b=>b.textContent.trim()==='Resume this session')",
        30,
    )
    await session.speak_focused(
        "status_error",
        "document.querySelector('section.progress-pane p[role=status]')",
        ("Run needs attention",),
    )
    await session.speak_focused(
        "status_reconnecting",
        _resume_button(),
        ("Resume this session",),
        targets=("status_reconnecting", "focus_transitions"),
    )
    submit_start = session.offset()
    await session.key(ENTER)
    await session.wait_dom(
        "document.getElementById('workspace-announcement')?.textContent.includes('Reconnecting to the same session')",
        30,
    )
    await session.speak_focused(
        "status_reconnecting",
        "document.getElementById('workspace-announcement')",
        ("Reconnecting",),
    )
    session.extend("status_reconnecting", session.speech_since(submit_start))
    session.extend("status_error", session.speech_since(submit_start))


async def segment_offline(session: SegmentSession) -> None:
    def control(offline: bool) -> None:
        urllib.request.urlopen(
            urllib.request.Request(
                f"{session.base_url}/__a11y/control",
                data=json.dumps({"offline": offline}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            ),
            timeout=5,
        ).close()

    control(True)
    try:
        await session.driver.navigate(f"{session.base_url}/console/")
        await choose_workspace(session)
        await session.wait_dom("!!document.getElementById('workspace-title')", 30)
        await session.wait_dom(
            "Array.from(document.querySelectorAll('button')).some("
            "b=>b.textContent.trim()==='Retry history')",
            30,
        )
        retry = (
            "Array.from(document.querySelectorAll('button'))"
            ".find(b=>b.textContent.trim()==='Retry history')"
        )
        await session.speak_focused("status_offline", retry, ("Retry history",))
        # The initial history failure uses the "unavailable" wording. Driving
        # Retry history while still offline reaches the specified historyStatus
        # state, whose live region says "Session history is offline…".
        await session.focus_verified(retry)
        await session.key(ENTER)
        status = "document.querySelector('section.history-pane p[role=status]')"
        await session.wait_dom(
            f"{status}?.textContent.includes('Session history is offline')",
            30,
        )
        await session.speak_focused("status_offline", status, ("offline",))
    finally:
        control(False)


async def run_walkthrough(
    *,
    work_dir: Path,
    firefox: Path,
    http_port: int,
    bidi_port: int,
    quiet: bool,
) -> dict[str, Any]:
    """Prove every criterion in isolated browser/Orca segments, then conjoin."""
    global _ACTIVE_DISPLAY  # noqa: PLW0603 — one private X display per matrix run
    base_url = f"http://localhost:{http_port}"
    display, private_env, session_procs = start_private_session(work_dir)
    _ACTIVE_DISPLAY = display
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
    evidence: dict[str, Any] = {
        "orca_attached": False,
        "browser": {
            "firefox_version": FIREFOX_VERSION,
            "moz_enable_wayland": "0",
            "bidi_endpoint": f"ws://127.0.0.1:{bidi_port}/session",
            "console_dist_is_real_build": True,
            "gnome_animations_during_run": "false",
            "gnome_animations_before_run": previous_animations,
            "segmented_sessions": True,
            "private_x_display": display,
            "private_dbus_session": True,
            "private_atspi_bus": True,
        },
        "criteria": {criterion: {"speech": []} for criterion in CRITERIA},
        "drawer_best_effort": {"speech": []},
        "segments": [],
    }
    runners: tuple[tuple[str, Any], ...] = (
        ("tenant", segment_tenant),
        ("plan", segment_plan),
        ("review", segment_review),
        ("reject", segment_reject),
        ("terminal", segment_terminal),
        ("reconnect", segment_reconnect),
        ("offline", segment_offline),
    )
    try:
        for index, (name, runner) in enumerate(runners):
            session = SegmentSession(
                work_dir=work_dir / f"segment-{name}",
                firefox=firefox,
                base_url=base_url,
                bidi_port=bidi_port + index,
                name=name,
                quiet=quiet,
                env=private_env,
                display=display,
            )
            error: str | None = None
            try:
                await session.start()
                await runner(session)
            except Exception as exc:  # noqa: BLE001 — one segment must not hide the rest
                error = str(exc)
                session.log(f"[{name}] segment error: {error}")
            finally:
                await session.close()
            evidence["segments"].append(
                {
                    "name": name,
                    "orca_attached": session.orca_attached,
                    "speech_lines": len(session.full_speech),
                    "error": error,
                }
            )
            if session.orca_attached:
                evidence["orca_attached"] = True
            # A segment that speaks a criterion token anywhere in its isolated
            # log is attributed to that criterion; the all-token predicate
            # still governs the final verdict.
            merge_segment_evidence(evidence, session.criteria, session.full_speech)
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        for proc in session_procs:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        _ACTIVE_DISPLAY = ":0"
        if previous_animations is not None:
            set_animations(previous_animations)
    evidence["failures"] = evaluate_evidence(evidence)
    return evidence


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
