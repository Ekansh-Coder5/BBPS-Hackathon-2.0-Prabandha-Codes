#Raspi code
import os
import cv2
import gi
import time
import json
import socket
import threading
import numpy as np
from flask import Flask, Response, make_response
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib
import hailo


HEF_PATH   = "resources/ekanshgoat.hef"
POST_SO    = "/usr/local/hailo/resources/so/libyolo_hailortpp_postprocess.so"
POST_FN    = "filter"      
SCORE_THR  = 0.40
IOU_THR    = 0.50
USE_TRACKER = True         
JPEG_QUALITY = 68

Gst.init(None)
app = Flask(__name__)

latest_frame = None
frame_lock = threading.Lock()

det_count = 0
det_lock = threading.Lock()

def pipeline_str():
    tracker = ""
    if USE_TRACKER:
        tracker = (
            "queue leaky=downstream max-size-buffers=10 ! "
            "hailotracker class-id=0 keep-new-frames=2 keep-tracked-frames=15 keep-lost-frames=2 "
            "iou-thr=0.7 init-iou-thr=0.6 qos=false ! "
        )
    return f"""
libcamerasrc !
video/x-raw,format=BGRx,width=640,height=640,framerate=30/1 !
videoconvert ! video/x-raw,format=RGB !
queue leaky=downstream max-size-buffers=10 !
hailonet hef-path={HEF_PATH} batch-size=1 vdevice-group-id=1
    nms-score-threshold={SCORE_THR} nms-iou-threshold={IOU_THR}
    output-format-type=HAILO_FORMAT_TYPE_FLOAT32 force-writable=true !
queue leaky=downstream max-size-buffers=10 !
hailofilter so-path={POST_SO} function-name={POST_FN} qos=false !
{tracker}
queue leaky=downstream max-size-buffers=10 !
hailooverlay !
videoconvert n-threads=2 qos=false ! video/x-raw,format=BGR !
appsink name=out_sink emit-signals=true max-buffers=4 drop=true sync=false
"""

def count_from_roi(buffer):
    """
    Accurate count using Hailo ROI
    """
    try:
        roi = hailo.get_roi_from_buffer(buffer)
        dets = roi.get_objects_typed(hailo.HAILO_DETECTION)

    except Exception:
        return 0

def on_new_sample(sink):
    global latest_frame, det_count
    sample = sink.emit("pull-sample")
    if not sample:
        return Gst.FlowReturn.OK

    buf = sample.get_buffer()

    n = count_from_roi(buf)

    caps = sample.get_caps().get_structure(0)
    w, h = caps.get_value("width"), caps.get_value("height")
    ok, info = buf.map(Gst.MapFlags.READ)
    if ok:
        try:
            frame = np.frombuffer(info.data, dtype=np.uint8).reshape((h, w, 3))
            with frame_lock:
                latest_frame = frame.copy()
        finally:
            buf.unmap(info)

    with det_lock:
        det_count = int(n)

    return Gst.FlowReturn.OK

def gst_thread():
    pipeline = Gst.parse_launch(pipeline_str())
    sink = pipeline.get_by_name("out_sink")
    sink.connect("new-sample", on_new_sample)

    bus = pipeline.get_bus()
    bus.add_signal_watch()

    def on_msg(bus, msg):
        if msg.type == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            print("GStreamer ERROR:", err, dbg)
        elif msg.type == Gst.MessageType.EOS:
            pipeline.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT, 0)

    bus.connect("message", on_msg)

    if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
        print("Failed to start pipeline.")
        return

    try:
        GLib.MainLoop().run()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.set_state(Gst.State.NULL)

def generate_frames():
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)]
    while True:
        with frame_lock:
            frame = None if latest_frame is None else latest_frame.copy()
        if frame is None:
            time.sleep(0.02)
            continue
        ok, buffer = cv2.imencode(".jpg", frame, params)
        if not ok:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/metrics")
def metrics():
    with det_lock:
        n = det_count
    resp = make_response(json.dumps({"det_count": n}))
    resp.headers["Content-Type"] = "application/json"
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp

def get_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()

if __name__ == "__main__":
    if not os.path.exists(HEF_PATH):
        raise FileNotFoundError(f"HEF not found: {HEF_PATH}")
    if not os.path.exists(POST_SO):
        raise FileNotFoundError(f"Postprocess .so not found: {POST_SO}")

    threading.Thread(target=gst_thread, daemon=True).start()
    ip = get_ip()
    print(f"\nStream:  http://{ip}:5000/video_feed")
    print(f"Metrics: http://{ip}:5000/metrics\n")
    app.run(host="0.0.0.0", port=5000, threaded=True)















