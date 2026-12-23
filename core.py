from __future__ import annotations
import base64
import csv
import importlib.util
import io
import json
import math
import os
import re
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse
from domain import Ledger, METHODS, integer, now_iso

ROOT = Path(os.environ.get("FLOWGATE_RESOURCE_DIR", Path(__file__).resolve().parent))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runtime" / "yolo"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)


def decode_image(data):
    import cv2
    import numpy as np
    if not isinstance(data, str) or len(data) > 8_000_000:
        raise ValueError("畫面資料過大或格式錯誤")
    blob = base64.b64decode(data.split(",")[-1], validate=True)
    frame = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[1] > 1920 or frame.shape[0] > 1920:
        raise ValueError("無法讀取畫面，或畫面超過 1920 像素")
    return frame


def jpeg(frame):
    import cv2
    ok, blob = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError("影像編碼失敗")
    return "data:image/jpeg;base64," + base64.b64encode(blob).decode()


class StreamReader:
    """Latest frame only: RTSP capture never builds an inference backlog."""
    def __init__(self, address):
        parsed = urlparse(address)
        if parsed.scheme not in ("rtsp", "rtsps") or not parsed.hostname:
            raise ValueError("請填入有效的 rtsp:// 或 rtsps:// 位址")
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.frame = None
        self.sequence = 0
        self.read_at = 0
        self.status = "connecting"
        self.thread = threading.Thread(target=self._run, args=(address,), daemon=True)
        self.thread.start()

    def _run(self, address):
        import cv2
        cap = None
        try:
            cap = cv2.VideoCapture(address, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000])
            if not cap.isOpened():
                self.status = "error"
                return
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.status = "disconnected"
                    return
                if frame.shape[1] > 1280:
                    frame = cv2.resize(frame, (1280, round(frame.shape[0]*1280/frame.shape[1])))
                with self.lock:
                    self.frame = frame
                    self.sequence += 1
                    self.read_at = time.monotonic()
                self.status = "ready"
        except Exception:
            # Never return a URL containing a camera password.
            self.status = "error"
        finally:
            if cap is not None:
                cap.release()

    def latest(self):
        with self.lock:
            if self.frame is None or time.monotonic()-self.read_at > 5:
                raise ValueError("串流尚未就緒或已中斷；請檢查網址、網路與帳號密碼")
            return self.frame.copy(), self.sequence, self.read_at

    def close(self):
        self.stop_event.set()


class Engine:
    def __init__(self):
        import cv2
        import numpy as np
        import torch
        from ultralytics import YOLO
        from tracking_legacy import COMMON
        self.cv2, self.np, self.torch = cv2, np, torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        from compute_device import choose_device
        self.device,self.device_name=choose_device(torch)
        weights = ROOT / "weights" / "yolo11m.pt"
        if not weights.is_file():
            raise ValueError("找不到 weights/yolo11m.pt，請使用完整專案包")
        self.model = YOLO(str(weights))
        self.weights=weights;self.model_class=YOLO;self.fallback_reason=None
        self.cfg = dict(COMMON)
        self.cfg['seed_clear_side']=True
        import random
        random.seed(self.cfg["seed"])
        np.random.seed(self.cfg["seed"])
        torch.manual_seed(self.cfg["seed"])
        cv2.setRNGSeed(self.cfg["seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.trackers = {}
        self.counters = {}

    def configure(self, gate, direction, quality):
        from tracking_legacy import validate_manual_gate
        width = integer(gate.get("frame_width"), "畫面寬度", 64, 1920)
        height = integer(gate.get("frame_height"), "畫面高度", 64, 1920)
        gate = validate_manual_gate(gate, width, height, self.cfg)
        if direction not in ("up", "down"):
            raise ValueError("請選擇進入方向")
        self.cfg.update(gate_p1=[gate["x1"], gate["y1"]], gate_p2=[gate["x2"], gate["y2"]],
            gate_frame_width=width, gate_frame_height=height, in_direction=direction,
            imgsz=1280 if quality == "standard" else 640)
        self.width, self.height = width, height
        # Warm up before the counting clock starts.
        sample = self.np.zeros((height, width, 3), self.np.uint8)
        try:
            self.detect(sample)
        except (RuntimeError,AssertionError,OSError):
            if self.device == "cpu":
                raise
            self.switch_to_cpu('GPU 初始化或暖機失敗')
            self.detect(sample)
        self.reset()
        return {**gate, "in_direction": direction}

    @property
    def device_type(self):return 'cuda' if isinstance(self.device,int) else 'cpu'

    def switch_to_cpu(self,reason):
        import gc
        self.device='cpu';self.device_name='CPU（GPU 無法使用，已自動切換）';self.fallback_reason=reason
        # Reload a clean CPU model so the cached CUDA predictor/context is not reused.
        old=self.model;self.model=None;del old;gc.collect()
        try:self.torch.cuda.empty_cache()
        except (RuntimeError,AssertionError,OSError):pass
        self.model=self.model_class(str(self.weights))

    def reset(self):
        from tracking_legacy import Counter, make_tracker
        self.trackers = {m: make_tracker(m, self.cfg, 5, self.device)[0] for m in METHODS}
        self.counters = {m: Counter(self.cfg, self.width, self.height, 5) for m in METHODS}
        self.frame_index = 0
        self.previous_time = None
        self.intervals = []

    def detect(self, frame):
        # Pass an explicit torch device: Ultralytics remaps integer GPU choices
        # through CUDA_VISIBLE_DEVICES and otherwise returns cuda:0. This keeps
        # the RTX 4050 selected even when another GPU occupies index 0.
        target=self.torch.device(f'cuda:{self.device}' if self.device_type=='cuda' else 'cpu')
        result = self.model.predict(frame, conf=self.cfg["conf"], iou=self.cfg["iou"],
            imgsz=self.cfg["imgsz"], classes=[0], max_det=self.cfg["max_det"],
            device=target, half=False, rect=True, verbose=False)[0]
        return result.boxes.data.cpu().numpy().copy().reshape(-1, 6)

    def process(self, frame, elapsed):
        from tracking_legacy import update_tracker
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError("攝影機解析度已改變，請停止後重新畫門線")
        if self.previous_time is not None and elapsed <= self.previous_time:
            raise ValueError("影格時間必須持續遞增")
        gap = self.previous_time is not None and elapsed-self.previous_time > self.cfg["max_cross_gap_s"]
        if gap:
            self.reset()
        elif self.previous_time is not None:
            self.intervals.append(elapsed-self.previous_time)
            self.intervals = self.intervals[-20:]
        if self.intervals:
            sampled_fps = len(self.intervals)/sum(self.intervals)
            retention_frames = max(1, round(sampled_fps*self.cfg["max_age_s"]))
            for tracker in self.trackers.values():
                tracker.max_time_lost = retention_frames
        self.previous_time = elapsed
        self.frame_index += 1
        began = time.perf_counter()
        fallback=False
        try:detections = self.detect(frame)
        except (RuntimeError,AssertionError,OSError) as exc:
            from compute_device import is_cuda_error
            if self.device=='cpu' or not is_cuda_error(exc):raise
            self.switch_to_cpu('GPU 推論失敗，已切換 CPU 並重設追蹤狀態')
            self.reset();self.previous_time=elapsed;self.frame_index=1;gap=True;fallback=True
            detections=self.detect(frame)
        detect_ms = (time.perf_counter()-began)*1000
        boxes, emitted, durations = {}, [], {}
        for method in METHODS:
            t0 = time.perf_counter()
            tracks = update_tracker(self.trackers[method], method, detections.copy(), frame)
            durations[method] = (time.perf_counter()-t0)*1000
            visible = []
            for tid, box, confidence, confirmed in tracks:
                x1, y1, x2, y2 = map(float, box)
                events = self.counters[method].observe(tid, (x1+x2)/2, y2,
                    self.frame_index, confirmed, time_sec=elapsed)
                emitted.extend((method, e) for e in events)
                if confirmed:
                    visible.append(dict(id=int(tid), box=[x1,y1,x2,y2], confidence=float(confidence)))
            boxes[method] = visible
            # Retain counters only while an ID can still be reacquired.
            counter = self.counters[method]
            counter.states = {k:v for k,v in counter.states.items() if elapsed-v["last_t"] <= 10}
            counter.events = counter.events[-100:]
            counter.rejected = counter.rejected[-100:]
        return dict(boxes=boxes, events=emitted, detection_ms=detect_ms,
            tracking_ms=durations, processing_ms=(time.perf_counter()-began)*1000,
            gap_reset=gap, gpu_fallback=fallback, detections=len(detections))


class Application:
    def __init__(self, runtime=None):
        self.runtime = Path(runtime) if runtime else ROOT / "runtime"
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.engine = None
        self.reader = None
        self.session = None
        self.ledger = None
        self.last_frame_wall = None
        self.started_mono = None
        self.last_stream_sequence = None
        self.last_persist = 0
        self.latest_metrics = {}
        self.active = False
        from point_scene import LineContactMonitor
        self.contact_monitor = LineContactMonitor()
        self.last_frame_request = time.monotonic()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _watchdog(self):
        while True:
            time.sleep(5)
            with self.lock:
                if self.active and time.monotonic()-self.last_frame_request > 25:
                    self.session["gaps"].append(dict(at=now_iso(), elapsed=self.session["elapsed"], reason="頁面超過 25 秒未送入新影格，已停止工作階段"))
                    self.stop()

    def dispatch(self, action, data=None):
        data = data or {}
        with self.lock:
            if action == "health":
                return dict(ready=all(importlib.util.find_spec(n) for n in ("cv2", "ultralytics", "torch", "lap")),
                    active=self.active, device=self.engine.device_name if self.engine else "尚未載入模型",
                    mode="colab" if "google.colab" in __import__("sys").modules else "local")
            if action == "catalog":
                return json.loads((ROOT/"examples/catalog.json").read_text(encoding="utf-8"))
            if action == "example":
                return self.example(data)
            if action == "example_media":
                key, method = data.get("id"), data.get("method")
                if key not in ("entrance", "top", "slope") or method not in METHODS:
                    raise ValueError("影片不存在")
                blob = (ROOT/"examples"/key/method/"annotated.mp4").read_bytes()
                return dict(url="data:video/mp4;base64,"+base64.b64encode(blob).decode())
            if action == "evidence":
                value = str(data.get("path", ""))
                if not re.fullmatch(r"[a-f0-9]{16}/(?:evidence|contacts)/\d{6}\.jpg", value):
                    raise ValueError("影像路徑不正確")
                return dict(image="data:image/jpeg;base64,"+base64.b64encode((self.runtime/value).read_bytes()).decode())
            if action == "rtsp_open":
                if self.active:
                    raise ValueError("請先停止目前工作階段")
                if self.reader:
                    self.reader.close()
                self.reader = StreamReader(str(data.get("url", "")))
                return dict(status="connecting")
            if action == "rtsp_preview":
                if not self.reader:
                    raise ValueError("請先連接 RTSP")
                frame, _, _ = self.reader.latest()
                return dict(image=jpeg(frame), width=frame.shape[1], height=frame.shape[0])
            if action == "rtsp_close":
                if self.active:
                    raise ValueError("請先停止辨識")
                if self.reader:
                    self.reader.close()
                    self.reader = None
                return dict(ok=True)
            if action == "start":
                return self.start(data)
            if action == "frame":
                return self.frame(data)
            if action == "state":
                return self.state()
            if action == "stop":
                return self.stop()
            if action == "review_contact":
                if not self.session:raise ValueError("尚無工作階段")
                contact=next((item for item in self.session.get("contacts",[]) if item["id"]==str(data.get("id"))),None)
                if contact is None:raise ValueError("找不到觸線提醒")
                if contact["status"]!="pending":raise ValueError("這筆提醒已完成查核")
                outcome=data.get("outcome")
                outcome={'有':'有通過','沒有':'未通過'}.get(outcome,outcome)
                if outcome not in ("有通過","未通過","無法判斷"):raise ValueError("請選擇有或沒有")
                contact.update(status="reviewed",operator=self.operator(dict(operator=data.get('operator') or self.session['operator'])),reason=str(data.get('reason') or '').strip()[:500],outcome=outcome,reviewed_at=now_iso())
                self.persist();return self.state()
            if action in ("review", "calibrate", "emergency"):
                if not self.session:
                    raise ValueError("尚無工作階段")
                if action == "review":
                    self.ledger.review(str(data.get("id")), data.get("decision"),
                        self.operator(dict(operator=data.get('operator') or self.session['operator'])), str(data.get('reason') or '').strip()[:500])
                elif action == "calibrate":
                    if not self.active:
                        raise ValueError("已結束的工作階段僅供查閱")
                    self.ledger.calibrate(data.get("target"), self.operator(data), self.reason(data))
                    self.engine.reset()
                    self.contact_monitor.__init__()
                else:
                    snapshot = dict(at=now_iso(), summary=self.ledger.summary(),
                        last_frame_at=self.session.get("last_frame_at"),
                        last_event=self.ledger.events[-1] if self.ledger.events else None,
                        note="依進出事件估算；不是逐人名冊，也無法偵測共同漏檢。")
                    self.session["emergencies"].append(snapshot)
                self.persist()
                return self.state()
            if action == "history":
                return self.history()
            if action == "load_history":
                if self.active:
                    raise ValueError("請先停止目前辨識")
                sid = str(data.get("id", ""))
                if not re.fullmatch(r"[a-f0-9]{16}", sid):
                    raise ValueError("紀錄代碼不正確")
                saved = json.loads((self.runtime/sid/"session.json").read_text(encoding="utf-8"))
                self.session, self.ledger = saved["session"], Ledger.from_dict(saved["ledger"])
                self.last_frame_wall = None
                self.session["status"] = "history"
                return self.state()
            if action == "export":
                return self.export()
            raise ValueError("不支援的操作")

    @staticmethod
    def operator(data):
        value = str(data.get("operator", "")).strip()[:80]
        if not value:
            raise ValueError("請填入操作人員")
        return value

    @staticmethod
    def reason(data):
        value = str(data.get("reason", "")).strip()[:500]
        if not value:
            raise ValueError("請填入原因，供日後核對")
        return value

    def start(self, data):
        if self.active:
            raise ValueError("已有辨識進行中，請先停止")
        initial = integer(data.get("initial"), "起始人數")
        capacity = integer(data.get("capacity"), "人數上限", 1)
        operator = self.operator(data)
        closing = str(data.get("closing", "17:00"))
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", closing):
            raise ValueError("收工時間格式需為 HH:MM")
        source = data.get("source", "camera")
        if source not in ("camera", "rtsp"):
            raise ValueError("請選擇攝影機來源")
        if source == "rtsp":
            if not self.reader:
                raise ValueError("請先連接 RTSP")
            self.reader.latest()
        if self.engine is None:
            try:
                self.engine = Engine()
            except ModuleNotFoundError as exc:
                raise ValueError("辨識環境未安裝完成，請先執行安裝程式或 Colab 安裝儲存格") from exc
        gate = self.engine.configure(data.get("gate", {}), data.get("direction"), data.get("quality"))
        self.ledger = Ledger(initial, gate["frame_width"], gate["frame_height"])
        self.session = dict(id=uuid.uuid4().hex[:16], started_at=now_iso(), status="active",
            source=source, operator=operator, initial=initial, capacity=capacity, closing=closing,
            gate=gate, device=self.engine.device_name, device_type=self.engine.device_type, image_size=self.engine.cfg["imgsz"],
            alerts=[], emergencies=[], gaps=[], contacts=[], frames=0, elapsed=0, last_frame_at=None)
        self.contact_monitor.__init__()
        self.active = True
        self.started_mono = time.monotonic()
        self.last_frame_request = time.monotonic()
        self.last_frame_wall = None
        self.last_stream_sequence = None
        self.latest_metrics = {}
        self.persist()
        return self.state()

    def frame(self, data):
        if not self.active:
            raise ValueError("辨識已停止")
        self.last_frame_request = time.monotonic()
        image = None
        if self.session["source"] == "rtsp":
            if not self.reader:
                raise ValueError("串流已關閉")
            frame, seq, captured_at = self.reader.latest()
            if seq == self.last_stream_sequence:
                return dict(unchanged=True, state=self.state())
            self.last_stream_sequence = seq
            elapsed = max(0.0, captured_at-self.started_mono)
            image = jpeg(frame)
        else:
            frame = decode_image(data.get("image"))
            elapsed = float(data.get("elapsed", 0))
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("影格時間錯誤")
        result = self.engine.process(frame, elapsed)
        self.accept_result(frame, elapsed, result)
        if image:
            result["image"] = image
        result.pop("events")
        result["state"] = self.state()
        return result

    def accept_result(self, frame, elapsed, result):
        import cv2
        self.last_frame_wall = time.monotonic()
        self.session.update(last_frame_at=now_iso(), frames=self.session["frames"]+1, elapsed=elapsed)
        self.session.update(device=self.engine.device_name,device_type=self.engine.device_type)
        self.latest_metrics = {k:result[k] for k in ("detection_ms", "tracking_ms", "processing_ms", "detections")}
        self.latest_metrics['outside_gate_rejections']={m:sum(e['reason']=='outside_gate' for e in counter.rejected) for m,counter in self.engine.counters.items()} if hasattr(self.engine,'counters') else {}
        if result["gap_reset"]:
            self.contact_monitor.__init__()
            self.session["gaps"].append(dict(at=now_iso(), elapsed=elapsed,
                reason="GPU 推論失敗，已切換 CPU 並重設追蹤狀態" if result.get('gpu_fallback') else "影格間隔超過允許跨線間隔（1.2 秒），已重設追蹤狀態"))
        if result.get('gpu_fallback'):
            self.ledger.advance(elapsed,flush=True)
            self.session['alerts'].append(dict(kind='gpu_fallback',message='GPU 無法使用，已自動切換 CPU。追蹤狀態已重設，請核對切換期間的進出情形。',at=now_iso()))
        for method, event in result["events"]:
            row=next((row for row in result['boxes'].get(method,[]) if row['id']==event['track_id']),None)
            if row is not None:event={**event,'box':list(row['box'])}
            path = self.runtime/self.session["id"]/"evidence"
            path.mkdir(exist_ok=True, parents=True)
            name = f"{len(self.ledger.raw)+1:06d}.jpg"
            ok, blob = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                (path/name).write_bytes(blob.tobytes())
            self.ledger.feed(method, {**event, "evidence":f"{self.session['id']}/evidence/{name}" if ok else None}, elapsed)
        self.ledger.advance(elapsed)
        contacts=self.contact_monitor.update(result["boxes"],elapsed,self.session["gate"])
        for contact in contacts:
            items=self.session.setdefault("contacts",[]);serial=len(items)+1
            path=self.runtime/self.session["id"]/"contacts";path.mkdir(exist_ok=True,parents=True)
            annotated=frame.copy()
            for method,rows in result["boxes"].items():
                color=(106,243,185) if method=="ByteTrack" else (255,186,105)
                for row in rows:
                    x1,y1,x2,y2=map(round,row["box"])
                    pad=3 if method=="BoT-SORT" else 0
                    cv2.rectangle(annotated,(x1-pad,y1-pad),(x2+pad,y2+pad),color,1)
                    cv2.putText(annotated,f"{'BT' if method=='ByteTrack' else 'BS'} {row['id']}",(x1,max(12,y1-4-pad)),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
            gate=self.session["gate"];cv2.line(annotated,(round(gate["x1"]),round(gate["y1"])),(round(gate["x2"]),round(gate["y2"])),(255,240,220),2)
            from review_target import draw_target
            draw_target(annotated,contact.get('box'))
            cv2.circle(annotated,(round(contact["x"]),round(contact["y"])),max(7,round(frame.shape[0]*.025)),(255,190,100),2)
            ok,blob=cv2.imencode(".jpg",annotated,[cv2.IMWRITE_JPEG_QUALITY,90]);name=f"{serial:06d}.jpg"
            if ok:(path/name).write_bytes(blob.tobytes())
            items.append(dict(**contact,id=str(serial),status="pending",clip_status="waiting",at=now_iso(),evidence=f"{self.session['id']}/contacts/{name}" if ok else None))
        self.last_frame_request = time.monotonic()
        if result["events"] or contacts or time.monotonic()-self.last_persist > 3:
            self.persist()

    def state(self):
        if not self.session:
            return dict(session=None)
        changed=False
        media_items=[('contacts',item) for item in self.session.get('contacts',[])]+[('events',item) for item in self.ledger.events if item.get('clip_status')!='not_requested']
        for category,contact in media_items:
            if contact.get("clip_status") in ("ready","partial","error"):continue
            metadata=self.runtime/self.session["id"]/category/f"{int(contact['id']):06d}.clip.json"
            if category=='events' and not contact.get('clip_status'):
                contact.update(clip_status='unavailable',clip_note='舊版未替這筆跨線事件錄製短片，僅保留當時截圖，無法事後還原。');changed=True;continue
            if contact.get('clip_status')=='unavailable':continue
            if not metadata.is_file() and self.session["status"]=="history":
                contact.update(clip_status="error",clip_note="這筆歷史提醒未留下可用短片，請搭配當下截圖查核。");changed=True;continue
            if metadata.is_file():
                try:clip=json.loads(metadata.read_text(encoding="utf-8"))
                except (ValueError,OSError):continue
                expected=f"{self.session['id']}/{category}/{int(contact['id']):06d}.mp4"
                if clip.get("clip")!=expected:continue
                fields=("clip_status","clip","before_seconds","after_seconds","duration_seconds","fps","max_frame_gap","clip_note")
                updates={key:clip[key] for key in fields if key in clip}
                if updates.get('clip_status') in ('ready','partial') and not (self.runtime/expected).is_file():
                    updates.update(clip_status='error',clip_note='短片檔案不存在，請搭配截圖查核。')
                if any(contact.get(key)!=value for key,value in updates.items()):contact.update(updates);changed=True
        if changed:self.persist()
        summary = self.ledger.summary()
        fresh = self.active and self.last_frame_wall is not None and time.monotonic()-self.last_frame_wall < 5
        local_now = now_iso()
        if self.active:
            alerts = []
            if summary["upper"] >= self.session["capacity"]:
                alerts.append(("capacity", "場內人數或待確認上界已達上限"))
            if local_now[:10] >= self.session["started_at"][:10] and (local_now[:10] > self.session["started_at"][:10] or local_now[11:16] >= self.session["closing"]) and summary["upper"] > 0:
                alerts.append(("closing", f"已到收工時間 {self.session['closing']}，仍需確認場內是否有人"))
            for alert in alerts:
                if not any(x["kind"] == alert[0] and x["at"][:10] == local_now[:10] for x in self.session["alerts"]):
                    self.session["alerts"].append(dict(kind=alert[0], message=alert[1], at=local_now, summary=summary, fresh=fresh))
                    self.persist()
        hourly = {}
        for event in self.ledger.events:
            if event["status"] not in ("agreed", "accepted"):
                continue
            bucket = (datetime.fromisoformat(self.session["started_at"])+timedelta(seconds=event["time_sec"])).strftime("%m/%d %H")
            hourly.setdefault(bucket, {"IN":0, "OUT":0})[event["direction"]] += 1
        return dict(session=self.session, summary=summary, hourly=hourly,
            events=self.ledger.events[-200:][::-1], audit=self.ledger.audit[-100:][::-1],
            event_clip_requests=[event for event in self.ledger.events if event.get('clip_status')=='waiting'],
            fresh=fresh, metrics=self.latest_metrics, raw_counts={m:dict(
                in_count=sum(e["method"] == m and e["direction"] == "IN" for e in self.ledger.raw),
                out_count=sum(e["method"] == m and e["direction"] == "OUT" for e in self.ledger.raw)) for m in METHODS},
            note="範圍僅涵蓋已觀測的不一致事件，不涵蓋共同漏檢；一致率不是準確率。")

    def stop(self):
        if self.session and self.active:
            self.ledger.advance(self.session["elapsed"], flush=True)
            self.active = False
            self.session.update(status="stopped", stopped_at=now_iso())
            self.persist()
        if self.reader:
            self.reader.close()
            self.reader = None
        return self.state()

    def persist(self):
        if not self.session:
            return
        folder = self.runtime/self.session["id"]
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder/"session.tmp"
        temporary.write_text(json.dumps(dict(session=self.session, ledger=self.ledger.to_dict()),
            ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(folder/"session.json")
        self.last_persist = time.monotonic()

    def history(self):
        rows = []
        for path in sorted(self.runtime.glob("*/session.json"), reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                s = data["session"]
                rows.append({**{k:s.get(k) for k in ("id", "started_at", "source", "status", "operator")},
                             "summary":Ledger.from_dict(data["ledger"]).summary()})
            except (ValueError, KeyError, OSError):
                continue
        return sorted(rows, key=lambda x:x["started_at"], reverse=True)

    def export(self):
        if not self.session:
            raise ValueError("尚無可匯出的紀錄")
        self.state()
        fields = ["id", "direction", "time_sec", "status", "sources", "reason", "created_at"]
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for event in self.ledger.events:
            row = {k:event[k] for k in fields}
            row["sources"] = json.dumps(row["sources"], ensure_ascii=False)
            writer.writerow(row)
        return dict(csv="\ufeff"+output.getvalue(),
            json=json.dumps(dict(session=self.session, ledger=self.ledger.to_dict(), summary=self.ledger.summary()), ensure_ascii=False, indent=2))

    def example(self, data):
        key = str(data.get("id", "slope"))
        if key not in ("entrance", "top", "slope"):
            raise ValueError("範例不存在")
        directory = ROOT/"examples"/key
        summaries, raw = {}, []
        for method in METHODS:
            summary = json.loads((directory/method/"summary.json").read_text(encoding="utf-8"))
            summaries[method] = {k:summary[k] for k in ("in_count", "out_count", "pipeline_fps", "mean_tracking_ms", "video_seconds", "width", "height")}
            with (directory/method/"events.csv").open(encoding="utf-8-sig", newline="") as handle:
                for event in csv.DictReader(handle):
                    event.update(time_sec=float(event["time_sec"]), x=float(event["x"]), y=float(event["y"]))
                    raw.append((method, event))
        ledger = Ledger(0, summary["width"], summary["height"])
        for method, event in raw:
            ledger.feed(method, event, event["time_sec"])
        ledger.advance(100000, flush=True)
        return dict(id=key, methods=summaries, fusion=ledger.summary(), events=ledger.events,
            gate=json.loads((directory/"ByteTrack"/"gate_settings.json").read_text(encoding="utf-8")))
