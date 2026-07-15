#!/usr/bin/env python3
"""Simple Wayland (GNOME) screen recorder.

Uses the xdg-desktop-portal ScreenCast API to get a PipeWire video stream,
keeps the last few frames in RAM, and saves one frame per second as a JPG
next to this script.

Run:  python3 recorder.py   (approve the "Share your screen" dialog once)
Stop: Ctrl+C
"""

import signal
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gio, GLib, Gst  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
RAM_FRAMES = 5          # how many recent frames to keep in RAM
SAVE_INTERVAL_SEC = 1   # save one frame this often
JPG_QUALITY = 90

PORTAL_BUS = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SCREENCAST_IFACE = "org.freedesktop.portal.ScreenCast"
REQUEST_IFACE = "org.freedesktop.portal.Request"


class Recorder:
    def __init__(self):
        self.bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self.loop = GLib.MainLoop()
        self.frames = deque(maxlen=RAM_FRAMES)  # last few frames in RAM
        self.session_handle = None
        self.pipeline = None
        self.request_counter = 0
        self.sender = self.bus.get_unique_name()[1:].replace(".", "_")

    # ---------- portal helpers ----------

    def _call(self, method, params):
        return self.bus.call_sync(
            PORTAL_BUS, PORTAL_PATH, SCREENCAST_IFACE, method,
            params, None, Gio.DBusCallFlags.NONE, -1, None,
        )

    def _request_call(self, method, params_builder, on_response):
        """Call a portal method that replies via a Request object's Response
        signal. Subscribe to the (predictable) request path before calling."""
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

    # ---------- portal flow: session -> sources -> start -> pipewire fd ----------

    def start(self):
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

        def build(token):
            return GLib.Variant("(oa{sv})", (self.session_handle, {
                "handle_token": GLib.Variant("s", token),
                "types": GLib.Variant("u", 1),        # 1 = monitor
                "cursor_mode": GLib.Variant("u", 2),  # 2 = embedded
            }))

        self._request_call("SelectSources", build, self._on_sources_selected)

    def _on_sources_selected(self, _results):
        print("Waiting for you to approve the screen share dialog...")

        def build(token):
            return GLib.Variant("(osa{sv})", (self.session_handle, "", {
                "handle_token": GLib.Variant("s", token),
            }))

        self._request_call("Start", build, self._on_started)

    def _on_started(self, results):
        node_id = results["streams"][0][0]
        fd_result, fd_list = self.bus.call_with_unix_fd_list_sync(
            PORTAL_BUS, PORTAL_PATH, SCREENCAST_IFACE, "OpenPipeWireRemote",
            GLib.Variant("(oa{sv})", (self.session_handle, {})),
            None, Gio.DBusCallFlags.NONE, -1, None, None,
        )
        fd = fd_list.get(fd_result.unpack()[0])
        print(f"Screen share approved (PipeWire node {node_id}). Recording...")
        self._start_pipeline(fd, node_id)

    # ---------- gstreamer ----------

    def _start_pipeline(self, fd, node_id):
        self.pipeline = Gst.parse_launch(
            f"pipewiresrc fd={fd} path={node_id} ! videoconvert ! "
            "video/x-raw,format=BGR ! appsink name=sink "
            "emit-signals=true max-buffers=2 drop=true"
        )
        sink = self.pipeline.get_by_name("sink")
        sink.connect("new-sample", self._on_new_sample)
        self.pipeline.set_state(Gst.State.PLAYING)
        GLib.timeout_add_seconds(SAVE_INTERVAL_SEC, self._save_frame)

    def _on_new_sample(self, sink):
        sample = sink.emit("pull-sample")
        buf = sample.get_buffer()
        caps = sample.get_caps().get_structure(0)
        w, h = caps.get_value("width"), caps.get_value("height")
        ok, info = buf.map(Gst.MapFlags.READ)
        if ok:
            frame = np.frombuffer(info.data, dtype=np.uint8)
            stride = len(frame) // h
            frame = frame.reshape(h, stride)[:, : w * 3].reshape(h, w, 3).copy()
            buf.unmap(info)
            self.frames.append(frame)
        return Gst.FlowReturn.OK

    def _save_frame(self):
        if self.frames:
            name = datetime.now().strftime("frame_%Y%m%d_%H%M%S.jpg")
            cv2.imwrite(
                str(SCRIPT_DIR / name), self.frames[-1],
                [cv2.IMWRITE_JPEG_QUALITY, JPG_QUALITY],
            )
            print(f"Saved {name} ({len(self.frames)} frames in RAM)")
        return True  # keep the timer running

    # ---------- lifecycle ----------

    def stop(self):
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
        self.loop.quit()

    def run(self):
        signal.signal(signal.SIGINT, lambda *_: self.stop())
        signal.signal(signal.SIGTERM, lambda *_: self.stop())
        self.start()
        self.loop.run()
        print("Stopped.")


if __name__ == "__main__":
    Gst.init(None)
    Recorder().run()
