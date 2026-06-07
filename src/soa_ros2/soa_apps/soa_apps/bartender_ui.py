#!/usr/bin/env python3
"""Bartender control GUI.

A small tkinter dashboard for the bimanual drink-making rig:
  * Live status (green/red) of the right wrist, left wrist and overhead cameras,
    with a Refresh button per wrist camera that restarts that arm's wrist YOLO.
  * Cocktail buttons. Each cocktail is (alcohol -> right arm, mixer -> left arm).
    The alcohol arm starts first; once it is a couple poses into its pour/toss
    (event 'right:pour:N'), the mixer arm starts in parallel.
  * A button per single liquid, for pouring just one.

It launches/owns the two wrist-YOLO processes (so Refresh can restart them) and
runs each drink by spawning `go_to_drink` processes with the right parameters.
Bringup is expected to already be running (see run_bartender.sh).
"""

import os
import signal
import subprocess
import threading
import time
import tkinter as tk

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String


YOLO_MODEL = '/home/ubuntu/techin517/alcohol_detection_model/yolo11n.pt'

# Cocktail -> (alcohol [right arm], mixer [left arm]).
COCKTAILS = {
    'Whiskey & Coke':    ('whiskey', 'coke'),
    'Whiskey Ginger':    ('whiskey', 'ginger_beer'),
    'Moscow Mule':       ('vodka',   'ginger_beer'),
    'Screwdriver':       ('vodka',   'orange_juice'),
    'Gin & Tonic':       ('gin',     'tonic_water'),
    'Gin Buck':          ('gin',     'ginger_beer'),
    'Tequila & Tonic':   ('tequila', 'tonic_water'),
    'Tequila Sunrise':   ('tequila', 'orange_juice'),
}

# Single liquids (all 8 shooters), grouped for layout.
ALCOHOLS = ['whiskey', 'vodka', 'gin', 'tequila']
MIXERS = ['coke', 'ginger_beer', 'orange_juice', 'tonic_water']

# "Bix Cup": pour ALL liquids into one cup, alternating arms
# (alcohol -> mixer -> alcohol -> mixer ...). Each step is sequential.
BIX_CUP_ORDER = [liquid for pair in zip(ALCOHOLS, MIXERS) for liquid in pair]

# label -> (image topic, wrist YOLO namespace or None for the overhead cam)
CAMERAS = {
    'Right wrist': ('/right_follower/image_raw', 'wrist_yolo_right'),
    'Left wrist':  ('/left_follower/image_raw',  'wrist_yolo_left'),
    'Middle (overhead)': ('/static_camera/overhead_cam/color/image_raw', None),
}

CAM_STALE_S = 2.0          # no frame for this long -> camera shown red


class YoloProc:
    """Owns one wrist-YOLO launch process so the UI can (re)start it."""

    def __init__(self, namespace, image_topic):
        self.namespace = namespace
        self.image_topic = image_topic
        self.proc = None

    def start(self):
        self.stop()
        self.proc = subprocess.Popen(
            ['ros2', 'launch', 'yolo_bringup', 'yolo.launch.py',
             f'namespace:={self.namespace}',
             f'model:={YOLO_MODEL}',
             f'input_image_topic:={self.image_topic}',
             'threshold:=0.15'],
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


class BartenderNode(Node):
    """ROS side: track camera liveness and go_to_drink progress events."""

    def __init__(self):
        super().__init__('bartender_ui')
        self._last_frame = {}        # image topic -> monotonic time of last frame
        self._events = []            # (monotonic time, 'arm:event') log
        self._lock = threading.Lock()

        # Image streams are usually best-effort; a best-effort sub also receives
        # from reliable publishers, so this works for both usb_cam and realsense.
        img_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        for topic, _ in CAMERAS.values():
            self.create_subscription(
                Image, topic,
                lambda _msg, t=topic: self._on_frame(t), img_qos)
        self.create_subscription(String, '/bartender/event', self._on_event, 10)

    def _on_frame(self, topic):
        self._last_frame[topic] = time.monotonic()

    def _on_event(self, msg):
        with self._lock:
            self._events.append((time.monotonic(), msg.data))

    def camera_live(self, topic):
        t = self._last_frame.get(topic)
        return t is not None and (time.monotonic() - t) < CAM_STALE_S

    def event_since(self, since, wanted):
        """True if event `wanted` was published after monotonic time `since`."""
        with self._lock:
            return any(t >= since and e == wanted for t, e in self._events)


class BartenderUI:
    def __init__(self, node):
        self.node = node
        self.yolos = {
            ns: YoloProc(ns, topic)
            for _, (topic, ns) in CAMERAS.items() if ns is not None
        }
        self._busy = False          # a drink is in progress
        self._cam_dots = {}         # label -> canvas widget

        self.root = tk.Tk()
        self.root.title('Bartender')
        self.root.configure(bg='#1e1e1e')
        self._build()
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)

        for y in self.yolos.values():
            y.start()
        self._tick_status()

    # ---- layout ---------------------------------------------------------- #

    def _build(self):
        pad = {'padx': 6, 'pady': 4}
        f = tk.Frame(self.root, bg='#1e1e1e')
        f.pack(fill='both', expand=True, padx=10, pady=10)

        tk.Label(f, text='Cameras', fg='white', bg='#1e1e1e',
                 font=('Helvetica', 13, 'bold')).grid(row=0, column=0,
                                                      columnspan=3, sticky='w')
        r = 1
        for label, (_topic, ns) in CAMERAS.items():
            dot = tk.Canvas(f, width=18, height=18, highlightthickness=0,
                            bg='#1e1e1e')
            dot.create_oval(2, 2, 16, 16, fill='grey', outline='')
            dot.grid(row=r, column=0, **pad)
            self._cam_dots[label] = dot
            tk.Label(f, text=label, fg='white', bg='#1e1e1e', width=18,
                     anchor='w').grid(row=r, column=1, sticky='w', **pad)
            if ns is not None:
                tk.Button(f, text='Refresh', width=8,
                          command=lambda n=ns: self._refresh_yolo(n)).grid(
                              row=r, column=2, **pad)
            r += 1

        tk.Label(f, text='Cocktails', fg='white', bg='#1e1e1e',
                 font=('Helvetica', 13, 'bold')).grid(row=r, column=0,
                                                      columnspan=3, sticky='w',
                                                      pady=(12, 2))
        r += 1
        cocktails = list(COCKTAILS.items())
        for i, (name, (alc, mix)) in enumerate(cocktails):
            b = tk.Button(f, text=f'{name}\n({alc} + {mix})', width=22, height=2,
                          bg='#2d4f6b', fg='white',
                          command=lambda a=alc, m=mix, nm=name:
                          self._make_cocktail(a, m, nm))
            b.grid(row=r + i // 2, column=(i % 2), columnspan=1, **pad, sticky='we')
        r += (len(cocktails) + 1) // 2

        # "Bix Cup" — all 8 liquids, alternating arms.
        tk.Button(f, text='🍹 BIX CUP  (all 8 liquids, alternating arms)',
                  height=2, bg='#7a2d6b', fg='white',
                  font=('Helvetica', 11, 'bold'),
                  command=self._make_bix_cup).grid(
                      row=r, column=0, columnspan=2, **pad, sticky='we')
        r += 1

        tk.Label(f, text='Single liquids', fg='white', bg='#1e1e1e',
                 font=('Helvetica', 13, 'bold')).grid(row=r, column=0,
                                                      columnspan=3, sticky='w',
                                                      pady=(12, 2))
        r += 1
        liquids = ALCOHOLS + MIXERS
        for i, liq in enumerate(liquids):
            colour = '#6b3a2d' if liq in ALCOHOLS else '#3a6b3a'
            b = tk.Button(f, text=liq, width=14, bg=colour, fg='white',
                          command=lambda lq=liq: self._pour_single(lq))
            b.grid(row=r + i // 2, column=(i % 2), **pad, sticky='we')
        r += (len(liquids) + 1) // 2

        self.status = tk.Label(f, text='Ready', fg='#9fd39f', bg='#1e1e1e',
                               anchor='w', font=('Helvetica', 11))
        self.status.grid(row=r, column=0, columnspan=3, sticky='we', pady=(12, 0))
        self._buttons_frame = f

    # ---- status polling -------------------------------------------------- #

    def _tick_status(self):
        for label, (topic, _ns) in CAMERAS.items():
            live = self.node.camera_live(topic)
            self._cam_dots[label].itemconfigure(
                1, fill=('#3ec03e' if live else '#c03e3e'))
        self.root.after(500, self._tick_status)

    def _set_status(self, text, ok=True):
        self.status.configure(text=text, fg='#9fd39f' if ok else '#e0a030')

    # ---- actions --------------------------------------------------------- #

    def _refresh_yolo(self, namespace):
        self._set_status(f'Restarting {namespace}...')
        threading.Thread(target=self.yolos[namespace].start, daemon=True).start()

    def _drink_cmd(self, shooter, arm, plan_retries=0):
        cmd = ['ros2', 'run', 'soa_apps', 'go_to_drink', '--ros-args',
               '-p', f'shooter_name:={shooter}',
               '-p', f'arm:={arm}',
               '-p', 'center_enable:=true',
               '-p', 'stop_after:=full']
        if plan_retries:
            # Overlapping arm: retry plans until MoveIt finds a window clear of
            # the other arm (single shared move_group, so plans can transiently
            # fail while the other arm moves through the shared workspace).
            cmd += ['-p', f'plan_retries:={plan_retries}']
        return cmd

    def _pour_single(self, liquid):
        if self._busy:
            return
        arm = 'left' if liquid in MIXERS else 'right'
        self._run_async(self._single_worker, liquid, arm)

    def _single_worker(self, liquid, arm):
        self._set_status(f'Pouring {liquid} ({arm} arm)...')
        subprocess.run(self._drink_cmd(liquid, arm))
        self._set_status(f'Done: {liquid}')

    def _make_cocktail(self, alcohol, mixer, name):
        if self._busy:
            return
        self._run_async(self._cocktail_worker, alcohol, mixer, name)

    def _cocktail_worker(self, alcohol, mixer, name):
        # Sequential: the alcohol (right) arm fully finishes its grab + pour/toss,
        # THEN the mixer (left) arm starts. The two arms never share the workspace
        # at the same time, so there's no planning conflict or collision risk.
        self._set_status(f'{name}: right arm grabbing {alcohol}...')
        subprocess.run(self._drink_cmd(alcohol, 'right'))
        self._set_status(f'{name}: left arm grabbing {mixer}...')
        subprocess.run(self._drink_cmd(mixer, 'left'))
        self._set_status(f'Done: {name}')

    def _make_bix_cup(self):
        if self._busy:
            return
        self._run_async(self._bix_cup_worker)

    def _bix_cup_worker(self):
        # Pour every liquid into one cup, alternating arms (alcohol -> mixer ...),
        # one at a time so the arms never share the workspace.
        n = len(BIX_CUP_ORDER)
        for i, liquid in enumerate(BIX_CUP_ORDER, 1):
            arm = 'left' if liquid in MIXERS else 'right'
            self._set_status(f'Bix Cup {i}/{n}: {arm} arm pouring {liquid}...')
            subprocess.run(self._drink_cmd(liquid, arm))
        self._set_status('Done: Bix Cup 🍹')

    # ---- async plumbing -------------------------------------------------- #

    def _run_async(self, worker, *args):
        self._busy = True
        self._set_buttons('disabled')

        def runner():
            try:
                worker(*args)
            except Exception as exc:  # noqa: BLE001
                self._set_status(f'Error: {exc}', ok=False)
            finally:
                self._busy = False
                self.root.after(0, lambda: self._set_buttons('normal'))

        threading.Thread(target=runner, daemon=True).start()

    def _set_buttons(self, state):
        for w in self._buttons_frame.winfo_children():
            if isinstance(w, tk.Button) and w.cget('text') != 'Refresh':
                w.configure(state=state)

    def _on_close(self):
        for y in self.yolos.values():
            y.stop()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main(args=None):
    rclpy.init(args=args)
    node = BartenderNode()
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    ui = BartenderUI(node)
    try:
        ui.run()
    finally:
        for y in ui.yolos.values():
            y.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
