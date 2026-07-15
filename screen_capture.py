#!/usr/bin/env python3
"""Wayland (portal/PipeWire) screen capture as an importable module.

Design goals:
- No disk round-trip: frames are handed to your code as BGR numpy arrays,
  ready for cv2 (OCR, preprocessing, ...).
- OCR-friendly: fires a callback only when the (optionally cropped) image
  CHANGED and then SETTLED, instead of on a dumb timer.
- Your callback runs on a worker thread, never on the GLib main loop, so
  slow OCR can't stall the capture pipeline.
- Portal restore token: the "Share your screen" dialog appears only once,
  ever (persist_mode=2). Token is stored in a small JSON file.
- Screenshot saving is now an opt-in debug feature (save_dir=...).

Usage from your main.py:

    from screen_capture import ScreenCapture

    def on_frame(frame):            # BGR np.ndarray, already cropped
        ...  # cv2 / PaddleOCR / MeCab pipeline here

    cap = ScreenCapture(on_frame=on_frame)
    cap.run()                       # blocks until Ctrl+C / stop()

Run standalone for a quick test:  python3 screen_capture.py
"""

from __future__ import annotations

import json
import queue
import signal
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gio, GLib, Gst  # noqa: E402

PORTAL_BUS = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SCREENCAST_IFACE = "org.freedesktop.portal.ScreenCast"
REQUEST_IFACE = "org.freedesktop.portal.Request"
SESSION_IFACE = "org.freedesktop.portal.Session"

# Source types bitmask for SelectSources
MONITOR = 1
WINDOW = 2
BOTH = MONITOR | WINDOW


class ScreenCapture:
    """Captures the screen/window via xdg-desktop-portal and delivers
    change-triggered frames to `on_frame` on a worker thread."""

    def __init__(
        self,
        on_frame: Optional[Callable[[np.ndarray], None]] = None,
        *,
        fps: int = 5,
        source_types: int = BOTH,
        region: Optional[Tuple[int, int, int, int]] = None,  # (x, y, w, h)
        change_threshold: float = 2.0,   # mean abs diff (0-255) to count as "changed"
        stability_frames: int = 2,       # consecutive calm frames before dispatch
        min_dispatch_interval: float = 0.5,  # seconds between callbacks
        save_dir: Optional[Path] = None,     # set to a dir to also save JPGs (debug)
        jpg_quality: int = 90,
        token_file: Optional[Path] = None,   # where the portal restore token lives
        show_cursor: bool = False,
    ):
        self.on_frame = on_frame
        self.fps = fps
        self.source_types = source_types
        self.region = region
        self.change_threshold = change_threshold
        self.stability_frames = stability_frames
        self.min_dispatch_interval = min_dispatch_interval
        self.save_dir = Path(save_dir) if save_dir else None
        self.jpg_quality = jpg_quality
        self.token_file = Path(token_file) if token_file else (
            Path(__file__).resolve().parent / "capture_token.json"
        )
        self.cursor_mode = 2 if show_cursor else 1  # 1=hidden, 2=embedded

        # --- runtime state ---
        self.bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self.loop = GLib.MainLoop()
        self.pipeline: Optional[Gst.Pipeline] = None
        self.session_handle: Optional[str] = None
        self.request_counter = 0
        self.sender = self.bus.get_unique_name()[1:].replace(".", "_")

        # change-detection state (touched only on the GStreamer streaming thread)
        self._prev_small: Optional[np.ndarray] = None
        self._last_sent_small: Optional[np.ndarray] = None
        self._pending_change = False
        self._stable_count = 0
        self._last_dispatch_ts = 0.0

        # worker thread: OCR/NLP must never block the pipeline
        self._work_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=2)
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._stopping = False

    # ------------------------------------------------------------------
    # portal plumbing
    # ------------------------------------------------------------------

    def _call(self, method, params):
        return self.bus.call_sync(
            PORTAL_BUS, PORTAL_PATH, SCREENCAST_IFACE, method,
            params, None, Gio.DBusCallFlags.NONE, -1, None,
        )

    def _request_call(self, method, params_builder, on_response):
        """Portal methods reply via a Request object's Response signal;
        subscribe on the predictable request path before calling."""
        self.request_counter += 1
        token = f"req{self.request_counter}"
        request_path = (
            f"/org/freedesktop/portal/desktop/request/{self.sender}/{token}"
        )

        def handler(bus, sender, path, iface, sig, params):
            self.bus.signal_unsubscribe(sub_id)
            code, results = params.unpack()
            if code != 0:
                print(f"Portal request '{method}' cancelled/failed (code {code}).")
                self.stop()
                return
            on_response(results)

        sub_id = self.bus.signal_subscribe(
            PORTAL_BUS, REQUEST_IFACE, "Response", request_path,
            None, Gio.DBusSignalFlags.NO_MATCH_RULE, handler,
        )
        self._call(method, params_builder(token))

    # ---------- session -> sources -> start -> pipewire fd ----------

    def _portal_start(self):
        self.request_counter += 1
        session_token = f"session{self.request_counter}"

        def build(token):
            return GLib.Variant("(a{sv})", ({
                "handle_token": GLib.Variant("s", token),
                "session_handle_token": GLib.Variant("s", session_token),
            },))

        self._request_call("CreateSession", build, self._on_session_created)

    def _on_session_created(self, results):
        self.session_handle = results["session_handle"]

        # If the user stops sharing from the system indicator, shut down cleanly.
        self.bus.signal_subscribe(
            PORTAL_BUS, SESSION_IFACE, "Closed", self.session_handle,
            None, Gio.DBusSignalFlags.NO_MATCH_RULE,
            lambda *a: (print("Portal session closed."), self.stop()),
        )

        options = {
            "types": GLib.Variant("u", self.source_types),
            "cursor_mode": GLib.Variant("u", self.cursor_mode),
            # 2 = persist until explicitly revoked -> dialog shows only once
            "persist_mode": GLib.Variant("u", 2),
        }
        token = self._load_restore_token()
        if token:
            options["restore_token"] = GLib.Variant("s", token)

        def build(handle_token):
            opts = dict(options)
            opts["handle_token"] = GLib.Variant("s", handle_token)
            return GLib.Variant("(oa{sv})", (self.session_handle, opts))

        self._request_call("SelectSources", build, self._on_sources_selected)

    def _on_sources_selected(self, _results):
        print("Waiting for screen share approval (skipped if a restore token exists)...")

        def build(token):
            return GLib.Variant("(osa{sv})", (self.session_handle, "", {
                "handle_token": GLib.Variant("s", token),
            }))

        self._request_call("Start", build, self._on_started)

    def _on_started(self, results):
        # Persist the restore token so the dialog never shows again.
        new_token = results.get("restore_token")
        if new_token:
            self._save_restore_token(new_token)

        node_id = results["streams"][0][0]
        fd_result, fd_list = self.bus.call_with_unix_fd_list_sync(
            PORTAL_BUS, PORTAL_PATH, SCREENCAST_IFACE, "OpenPipeWireRemote",
            GLib.Variant("(oa{sv})", (self.session_handle, {})),
            None, Gio.DBusCallFlags.NONE, -1, None, None,
        )
        fd = fd_list.get(fd_result.unpack()[0])
        print(f"Capture running (PipeWire node {node_id}, {self.fps} fps cap).")
        self._start_pipeline(fd, node_id)

    def _load_restore_token(self) -> Optional[str]:
        try:
            return json.loads(self.token_file.read_text()).get("restore_token")
        except (OSError, ValueError):
            return None

    def _save_restore_token(self, token: str):
        try:
            self.token_file.write_text(json.dumps({"restore_token": token}))
        except OSError as e:
            print(f"Warning: could not save restore token: {e}")

    # ------------------------------------------------------------------
    # gstreamer
    # ------------------------------------------------------------------

    def _start_pipeline(self, fd, node_id):
        # videorate caps the stream to `fps` BEFORE videoconvert, so we don't
        # pay for converting 60 fps we'd only throw away.
        self.pipeline = Gst.parse_launch(
            f"pipewiresrc fd={fd} path={node_id} ! "
            f"videorate drop-only=true ! video/x-raw,framerate={self.fps}/1 ! "
            "videoconvert ! video/x-raw,format=BGR ! "
            "appsink name=sink emit-signals=true max-buffers=2 drop=true"
        )
        sink = self.pipeline.get_by_name("sink")
        sink.connect("new-sample", self._on_new_sample)

        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::error", self._on_pipeline_error)
        bus.connect("message::eos", lambda *a: self.stop())

        self.pipeline.set_state(Gst.State.PLAYING)

    def _on_pipeline_error(self, _bus, msg):
        err, dbg = msg.parse_error()
        print(f"GStreamer error: {err.message}\n{dbg or ''}")
        self.stop()

    def _on_new_sample(self, sink):
        sample = sink.emit("pull-sample")
        buf = sample.get_buffer()
        caps = sample.get_caps().get_structure(0)
        w, h = caps.get_value("width"), caps.get_value("height")
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            flat = np.frombuffer(info.data, dtype=np.uint8)
            stride = len(flat) // h
            frame = flat.reshape(h, stride)[:, : w * 3].reshape(h, w, 3)
            frame = self._crop(frame)
            self._detect_change(frame)
        finally:
            buf.unmap(info)
        return Gst.FlowReturn.OK

    def _crop(self, frame: np.ndarray) -> np.ndarray:
        if not self.region:
            return frame
        x, y, w, h = self.region
        H, W = frame.shape[:2]
        x, y = max(0, x), max(0, y)
        return frame[y: min(y + h, H), x: min(x + w, W)]

    # ---------- change detection: fire only on changed-and-settled ----------

    def _detect_change(self, frame: np.ndarray):
        small = cv2.cvtColor(
            cv2.resize(frame, (0, 0), fx=0.25, fy=0.25,
                       interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        if self._prev_small is not None and self._prev_small.shape == small.shape:
            diff = float(cv2.absdiff(small, self._prev_small).mean())
            if diff > self.change_threshold:
                self._pending_change = True
                self._stable_count = 0
            elif self._pending_change:
                self._stable_count += 1
                if self._stable_count >= self.stability_frames:
                    self._pending_change = False
                    self._maybe_dispatch(frame, small)
        self._prev_small = small

    def _maybe_dispatch(self, frame: np.ndarray, small: np.ndarray):
        now = GLib.get_monotonic_time() / 1e6
        if now - self._last_dispatch_ts < self.min_dispatch_interval:
            return
        # dedupe: content settled back to what we already sent (e.g. a popup
        # appeared and disappeared) -> don't re-OCR identical text
        if (
            self._last_sent_small is not None
            and self._last_sent_small.shape == small.shape
            and float(cv2.absdiff(small, self._last_sent_small).mean())
            <= self.change_threshold
        ):
            return
        self._last_dispatch_ts = now
        self._last_sent_small = small.copy()

        frame = frame.copy()  # detach from the GStreamer buffer
        if self.save_dir:
            self._save_debug_jpg(frame)
        try:
            self._work_q.put_nowait(frame)
        except queue.Full:
            pass  # OCR is busy; skip this frame rather than build a backlog

    def _save_debug_jpg(self, frame: np.ndarray):
        self.save_dir.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("frame_%Y%m%d_%H%M%S_%f.jpg")
        cv2.imwrite(str(self.save_dir / name), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, self.jpg_quality])

    # ---------- worker: user callback runs here, off the GLib loop ----------

    def _worker_loop(self):
        while True:
            frame = self._work_q.get()
            if frame is None:  # sentinel from stop()
                return
            if self.on_frame is None:
                continue
            try:
                self.on_frame(frame)
            except Exception:
                print("on_frame callback raised:")
                traceback.print_exc()

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def forget_authorization(self):
        """Delete the stored restore token (forces the dialog next run)."""
        self.token_file.unlink(missing_ok=True)

    def stop(self):
        if self._stopping:
            return
        self._stopping = True
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
        try:
            self._work_q.put_nowait(None)
        except queue.Full:
            pass
        self.loop.quit()

    def run(self):
        """Blocking: starts capture and runs the GLib main loop."""
        Gst.init(None)
        signal.signal(signal.SIGINT, lambda *_: self.stop())
        signal.signal(signal.SIGTERM, lambda *_: self.stop())
        self._worker.start()
        self._portal_start()
        self.loop.run()
        print("Stopped.")

    def run_in_thread(self) -> threading.Thread:
        """Non-blocking alternative: run the GLib loop on a background thread."""
        t = threading.Thread(target=self.run, daemon=True)
        t.start()
        return t


# ----------------------------------------------------------------------
# standalone smoke test
# ----------------------------------------------------------------------

if __name__ == "__main__":
    def demo(frame: np.ndarray):
        print(f"new stable frame: {frame.shape[1]}x{frame.shape[0]}")

    ScreenCapture(
        on_frame=demo,
        save_dir=Path(__file__).resolve().parent / "debug_frames",  # comment out to disable
    ).run()