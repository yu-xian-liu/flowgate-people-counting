# Extracted from the supplied notebook; see PROVENANCE.json.
import math, colorsys
from types import SimpleNamespace
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.bot_sort import BOTSORT
COMMON = dict(model='yolo11m.pt', conf=0.1, iou=0.5, imgsz=1280, max_det=200, classes=[0], half=False, line_ratio=0.1, margin_ratio=0.01, stable_frames=2, min_observations=3, cooldown_s=1.0, max_cross_gap_s=1.2, max_age_s=1.5, trail_seconds=3.0, trail_max_gap_s=0.35, trail_thickness=3, seed=0, track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25, match_thresh=0.8, fuse_score=True)

def color_for(tid):
    hue = int(tid) * 0.61803398875 % 1
    r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 1.0)
    return (int(b * 255), int(g * 255), int(r * 255))

class Counter:
    """以人物腳點到線的有號垂直距離判斷兩側，並限制在線段端點之內。"""

    def __init__(self, cfg, width, height, fps):
        self.cfg, self.width, self.fps = (cfg, width, fps)
        y = int(cfg.get('gate_y', int(height * cfg['line_ratio'])))
        p1 = cfg.get('gate_p1', [int(cfg.get('gate_x_left', 0)), y])
        p2 = cfg.get('gate_p2', [int(cfg.get('gate_x_right', width - 1)), y])
        gate = validate_manual_gate(dict(x1=p1[0], y1=p1[1], x2=p2[0], y2=p2[1], frame_width=cfg.get('gate_frame_width', width), frame_height=cfg.get('gate_frame_height', height)), width, height, cfg)
        self.p1 = (gate['x1'], gate['y1'])
        self.p2 = (gate['x2'], gate['y2'])
        self.dx = self.p2[0] - self.p1[0]
        self.dy = self.p2[1] - self.p1[1]
        self.length = math.hypot(self.dx, self.dy)
        self.left, self.right = (self.p1[0], self.p2[0])
        self.line = round((self.p1[1] + self.p2[1]) / 2)
        self.band = max(1, round(height * cfg['margin_ratio']))
        self.in_direction = cfg.get('in_direction', 'up')
        if self.in_direction not in ('up', 'down'):
            raise ValueError('進入方向必須為 up 或 down。')
        self.states, self.events, self.rejected = ({}, [], [])
        self.n_in = self.n_out = 0

    def signed_distance(self, x, y):
        return (self.dx * (y - self.p1[1]) - self.dy * (x - self.p1[0])) / self.length

    def observe(self, tid, x, y, frame, confirmed, time_sec=None):
        t = (frame - 1) / self.fps if time_sec is None else time_sec
        s = self.states.setdefault(tid, dict(last_t=t, last_frame=frame - 1, side=None, candidate=None, run=0, first=None, anchor=None, seen=0, last_event=-1000000000.0, pending=[]))
        if t - s['last_t'] > self.cfg['max_cross_gap_s']:
            s.update(side=None, candidate=None, run=0, first=None, anchor=None, seen=0, pending=[])
        if frame - s['last_frame'] > 1:
            s.update(candidate=None, run=0)
        s.update(last_t=t, last_frame=frame)
        s['seen'] += 1
        point = (float(x), float(y), t)
        distance = self.signed_distance(x, y)
        side = -1 if distance < -self.band else 1 if distance > self.band else 0
        if not side:
            s.update(candidate=None, run=0)
        else:
            if s['candidate'] != side:
                s.update(candidate=side, run=1, first=point)
            else:
                s['run'] += 1
            if s['run'] >= self.cfg['stable_frames']:
                if s['side'] is not None and s['side'] != side:
                    a, b = (s['anchor'], s['first'])
                    if a is not None and b[2] > a[2]:
                        da, db = (self.signed_distance(a[0], a[1]), self.signed_distance(b[0], b[1]))
                        if abs(db - da) > 1e-12:
                            alpha = -da / (db - da)
                            cross_x = a[0] + alpha * (b[0] - a[0])
                            cross_y = a[1] + alpha * (b[1] - a[1])
                            cross_t = a[2] + alpha * (b[2] - a[2])
                            u = ((cross_x - self.p1[0]) * self.dx + (cross_y - self.p1[1]) * self.dy) / self.length ** 2
                            movement = 'UP' if side == -1 else 'DOWN'
                            event = dict(event_id=0, track_id=tid, direction='IN' if movement.lower() == self.in_direction else 'OUT', movement=movement, time_sec=round(cross_t, 6), confirm_frame=frame, x=round(cross_x, 3), y=round(cross_y, 3), observations=s['seen'])
                            reason = None
                            if not -1e-09 <= u <= 1 + 1e-09:
                                reason = 'outside_gate'
                            elif s['seen'] < self.cfg['min_observations']:
                                reason = 'too_few_observations'
                            elif cross_t - s['last_event'] < self.cfg['cooldown_s']:
                                reason = 'cooldown'
                            if reason:
                                self.rejected.append({**event, 'reason': reason})
                            else:
                                s['pending'].append(event)
                                s['last_event'] = cross_t
                s['side'] = side
                s['anchor'] = point
        # Desktop mode can establish the approach side from one observation
        # well outside the line band. Two opposite-side observations and the
        # existing minimum total observations are still required to count.
        # The supplied notebook's default remains unchanged.
        if self.cfg.get('seed_clear_side') and s['side'] is None and s['seen']==1 and abs(distance)>=self.band*3:
            s.update(side=side,anchor=point)
        emitted = []
        if confirmed and s['seen'] >= self.cfg['min_observations']:
            for event in s['pending']:
                event.update(event_id=len(self.events) + 1, confirm_frame=frame)
                self.events.append(event)
                emitted.append(event)
                self.n_in += event['direction'] == 'IN'
                self.n_out += event['direction'] == 'OUT'
            s['pending'].clear()
        return emitted

def make_tracker(method, cfg, fps, device):
    max_age = max(1, round(fps * cfg['max_age_s']))
    opts = {k: cfg[k] for k in ('track_high_thresh', 'track_low_thresh', 'new_track_thresh', 'match_thresh', 'fuse_score')}
    opts.update(tracker_type='botsort' if method == 'BoT-SORT' else 'bytetrack', track_buffer=max_age)
    if method == 'BoT-SORT':
        opts.update(gmc_method='sparseOptFlow', proximity_thresh=0.5, appearance_thresh=0.8, with_reid=False, model='auto')
    cls = BOTSORT if method == 'BoT-SORT' else BYTETracker
    return (cls(SimpleNamespace(**opts), frame_rate=30), opts)

def update_tracker(tracker, method, detections, frame):
    """輸出 tid, 原始偵測 xyxy, confidence, confirmed，避免混用預測框。"""
    tracks = tracker.update(Boxes(detections, frame.shape[:2]), frame)
    rows = []
    high_indices = np.flatnonzero(detections[:, 4] >= tracker.args.track_high_thresh)
    low_indices = np.flatnonzero((detections[:, 4] > tracker.args.track_low_thresh) & (detections[:, 4] < tracker.args.track_high_thresh))
    for tr in tracks:
        subset = high_indices if tr[5] >= tracker.args.track_high_thresh else low_indices
        local_index = int(tr[-1])
        if not 0 <= local_index < len(subset):
            raise RuntimeError('追蹤器 API 的偵測索引格式改變，請檢查套件版本。')
        index = int(subset[local_index])
        det = detections[index]
        if not np.isclose(det[4], tr[5], rtol=1e-05, atol=1e-07):
            raise RuntimeError('追蹤器與原始偵測框信心分數不一致。')
        rows.append((int(tr[4]), det[:4].astype(float), float(det[4]), True))
    return rows

def validate_manual_gate(gate, width, height, cfg):
    if not isinstance(gate, dict):
        raise ValueError('已取消門線設定。')
    keys = ['x1', 'y1', 'x2', 'y2']
    if not all((k in gate for k in keys)):
        gate = {**gate, 'x1': gate.get('x_left'), 'y1': gate.get('y'), 'x2': gate.get('x_right'), 'y2': gate.get('y')}
    values = []
    for k in keys:
        v = gate.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (not math.isfinite(v)):
            raise ValueError('門線座標格式不正確。')
        values.append(int(round(v)))
    x1, y1, x2, y2 = values
    if x1 > x2:
        x1, y1, x2, y2 = (x2, y2, x1, y1)
    if int(gate.get('frame_width', width)) != width or int(gate.get('frame_height', height)) != height:
        raise ValueError('門線設定與影片尺寸不同。')
    band = max(1, round(height * cfg['margin_ratio']))
    if not (0 <= x1 < x2 <= width - 1 and x2 - x1 >= 2 and (band + 1 <= y1 <= height - band - 2) and (band + 1 <= y2 <= height - band - 2)):
        raise ValueError('兩端點需在畫面內，且至少有 2 像素水平距離，以區分線的上／下側。')
    return dict(x1=x1, y1=y1, x2=x2, y2=y2, frame_width=width, frame_height=height)
