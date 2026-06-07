#!/usr/bin/env python3
"""Web bartender bridge.

Serves the designed React UI (soa_apps/web/) and bridges it to the robot:

  * UI -> robot:  the page POSTs an order to /order when a drink is tapped
                  ({type, id, name, recipe:[liquid tokens in pour order]}).
                  Each liquid is made by spawning `go_to_drink` (alcohol -> right
                  arm, mixer -> left arm), sequentially.
  * robot -> UI:  go_to_drink publishes phase events on /bartender/event
                  (<arm>:seeing|grabbing|pouring|tossing|done); camera liveness is
                  polled from the image topics. Both are streamed to the browser
                  over Server-Sent Events (/events), which drives the page's
                  window.GLERobot / window.GLECameras hooks.

It also launches/owns the two wrist-YOLO processes, like the tkinter UI did.
Bringup is expected to already be running (see run_bartender.sh).
"""

import json
import os
import queue
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

PORT = 8088
YOLO_MODEL = '/home/ubuntu/techin517/alcohol_detection_model/yolo11n.pt'

MIXERS = {'coke', 'ginger_beer', 'orange_juice', 'tonic_water'}
PHASES = {'seeing', 'grabbing', 'pouring', 'tossing'}

# UI camera key -> (image topic, wrist YOLO namespace or None for the overhead)
CAMERAS = {
    'right':    ('/right_follower/image_raw', 'wrist_yolo_right'),
    'left':     ('/left_follower/image_raw',  'wrist_yolo_left'),
    'overhead': ('/static_camera/overhead_cam/color/image_raw', None),
}
CAM_STALE_S = 2.0


def web_dir():
    """Locate the served web assets (installed share dir, else source tree)."""
    try:
        d = os.path.join(get_package_share_directory('soa_apps'), 'web')
        if os.path.isfile(os.path.join(d, 'index.html')):
            return d
    except Exception:
        pass
    src = os.path.join(os.path.dirname(__file__), '..', 'web')
    return os.path.abspath(src)


class YoloProc:
    """Owns one wrist-YOLO launch process so it can be (re)started."""

    def __init__(self, namespace, image_topic):
        self.namespace, self.image_topic, self.proc = namespace, image_topic, None

    def start(self):
        self.stop()
        self.proc = subprocess.Popen(
            ['ros2', 'launch', 'yolo_bringup', 'yolo.launch.py',
             f'namespace:={self.namespace}', f'model:={YOLO_MODEL}',
             f'input_image_topic:={self.image_topic}', 'threshold:=0.15'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        self.proc = None


class Bridge(Node):
    def __init__(self):
        super().__init__('bartender_web')
        self._last_frame = {}
        self._cam_state = {}            # key -> 'online'/'offline'
        self._sse_clients = []             # list of queue.Queue (SSE subscribers)
        self._sse_lock = threading.Lock()
        self._busy = False

        self.yolos = {
            ns: YoloProc(ns, topic)
            for _, (topic, ns) in CAMERAS.items() if ns is not None
        }
        for y in self.yolos.values():
            y.start()

        img_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        for _key, (topic, _ns) in CAMERAS.items():
            self.create_subscription(
                Image, topic, lambda _m, t=topic: self._on_frame(t), img_qos)
        self.create_subscription(String, '/bartender/event', self._on_event, 10)
        self.create_timer(0.5, self._poll_cameras)

    # ---- ROS callbacks ---- #

    def _on_frame(self, topic):
        self._last_frame[topic] = time.monotonic()

    def _on_event(self, msg):
        # '<arm>:<event>' — forward the four UI phases, ignore the rest.
        _arm, _, ev = msg.data.partition(':')
        if ev in PHASES:
            self.broadcast({'type': 'phase', 'phase': ev})

    def _poll_cameras(self):
        changed = False
        state = {}
        for key, (topic, _ns) in CAMERAS.items():
            t = self._last_frame.get(topic)
            live = t is not None and (time.monotonic() - t) < CAM_STALE_S
            state[key] = 'online' if live else 'offline'
            if self._cam_state.get(key) != state[key]:
                changed = True
        self._cam_state = state
        if changed:
            self.broadcast({'type': 'cameras', 'cameras': state})

    # ---- SSE plumbing ---- #

    def add_client(self):
        q = queue.Queue()
        with self._sse_lock:
            self._sse_clients.append(q)
        # Send current camera status immediately so the lights populate.
        q.put({'type': 'cameras', 'cameras': self._cam_state})
        return q

    def remove_client(self, q):
        with self._sse_lock:
            if q in self._sse_clients:
                self._sse_clients.remove(q)

    def broadcast(self, msg):
        with self._sse_lock:
            for q in self._sse_clients:
                q.put(msg)

    # ---- order handling ---- #

    def handle_order(self, order):
        if self._busy:
            return False
        recipe = order.get('recipe') or []
        if not recipe:
            return False
        self._busy = True
        threading.Thread(target=self._run_order, args=(recipe,),
                         daemon=True).start()
        return True

    def _run_order(self, recipe):
        try:
            for liquid in recipe:
                arm = 'left' if liquid in MIXERS else 'right'
                self.get_logger().info(f'Order: {arm} arm -> {liquid}')
                subprocess.run(
                    ['ros2', 'run', 'soa_apps', 'go_to_drink', '--ros-args',
                     '-p', f'shooter_name:={liquid}', '-p', f'arm:={arm}',
                     '-p', 'center_enable:=true', '-p', 'stop_after:=full'])
        finally:
            self.broadcast({'type': 'finish'})
            self._busy = False

    def shutdown(self):
        for y in self.yolos.values():
            y.stop()


class Handler(BaseHTTPRequestHandler):
    bridge = None
    root = None

    def log_message(self, *a):
        pass

    def _send_file(self, path):
        full = os.path.normpath(os.path.join(self.root, path.lstrip('/')))
        if not full.startswith(self.root) or not os.path.isfile(full):
            self.send_error(404)
            return
        ctype = ('text/html' if full.endswith('.html')
                 else 'text/babel' if full.endswith('.jsx')
                 else 'image/png' if full.endswith('.png')
                 else 'application/octet-stream')
        data = open(full, 'rb').read()
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/' or self.path == '/index.html':
            self._send_file('index.html')
        elif self.path == '/events':
            self._sse()
        else:
            self._send_file(self.path.split('?')[0])

    def _sse(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'keep-alive')
        self.end_headers()
        q = self.bridge.add_client()
        try:
            while True:
                try:
                    msg = q.get(timeout=15)
                    self.wfile.write(f'data: {json.dumps(msg)}\n\n'.encode())
                except queue.Empty:
                    self.wfile.write(b': keepalive\n\n')   # comment, keeps conn
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.bridge.remove_client(q)

    def do_POST(self):
        if self.path != '/order':
            self.send_error(404)
            return
        n = int(self.headers.get('Content-Length', 0))
        try:
            order = json.loads(self.rfile.read(n) or b'{}')
        except Exception:
            order = {}
        ok = self.bridge.handle_order(order)
        self.send_response(200 if ok else 409)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps({'accepted': ok}).encode())


def main(args=None):
    rclpy.init(args=args)
    bridge = Bridge()

    Handler.bridge = bridge
    Handler.root = web_dir()
    ThreadingHTTPServer.allow_reuse_address = True
    # Bind the first free port from PORT upward, so a stale/orphaned listener on
    # one port never blocks startup. The chosen port is written to a file the
    # launcher reads to open the browser.
    server = None
    for port in range(PORT, PORT + 16):
        try:
            server = ThreadingHTTPServer(('0.0.0.0', port), Handler)
            break
        except OSError:
            continue
    if server is None:
        bridge.get_logger().error(
            f'No free port in {PORT}..{PORT + 15}; aborting.')
        bridge.shutdown(); bridge.destroy_node(); rclpy.shutdown()
        return
    chosen = server.server_address[1]
    try:
        with open('/tmp/bartender_web_port', 'w') as f:
            f.write(str(chosen))
    except Exception:  # noqa: BLE001
        pass
    threading.Thread(target=server.serve_forever, daemon=True).start()
    bridge.get_logger().info(
        f'Bartender web UI: http://localhost:{chosen}  (serving {Handler.root})')

    try:
        rclpy.spin(bridge)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001 - never leave the socket orphaned
        bridge.get_logger().error(f'bridge stopped: {exc}')
    finally:
        # Each step guarded so one failure can't skip the rest (a half-cleanup is
        # what leaves the listening socket orphaned and the port stuck "in use").
        for step in (server.shutdown, server.server_close, bridge.shutdown,
                     bridge.destroy_node, rclpy.shutdown):
            try:
                step()
            except Exception:  # noqa: BLE001
                pass


if __name__ == '__main__':
    main()
