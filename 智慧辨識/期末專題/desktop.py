"""Native Qt desktop application. No browser, web server, or cloud services."""
from __future__ import annotations
import argparse
import base64
import json
import os
import sys
import threading
import time
import traceback
import faulthandler
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

FROZEN = bool(getattr(sys, "frozen", False))
APP_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
os.environ["FLOWGATE_RESOURCE_DIR"] = str(RESOURCE_DIR)
os.environ["YOLO_CONFIG_DIR"] = str(APP_DIR / "設定" / "yolo")
os.environ["TORCH_HOME"] = str(APP_DIR / "設定" / "torch")
os.environ["MPLCONFIGDIR"] = str(APP_DIR / "設定" / "matplotlib")
os.environ["XDG_CACHE_HOME"] = str(APP_DIR / "設定" / "cache")
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
# Initialize OpenCV's worker policy before capture or Qt preview uses it.
# Its global thread pool must not be reconfigured from an inference QThread.
import cv2
cv2.setNumThreads(1)

from PySide6.QtCore import Qt, QThread, QTimer, Signal, Slot, QObject, QRectF, QPointF, QUrl, QTime
from PySide6.QtGui import QPainter, QPen, QColor, QImage, QPixmap, QFont, QIntValidator, QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QComboBox, QLineEdit,
    QSpinBox, QTimeEdit, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox,
    QSplitter, QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView,
    QDialog, QDialogButtonBox, QMessageBox, QFileDialog, QInputDialog,
    QListWidget, QProgressBar, QScrollArea, QAbstractItemView,
    QSlider,
)
from point_scene import PointScene
from review_clips import ReviewRecorder
from camera_devices import CameraPreferences,camera_catalog,resolve_camera,selected_device_id

METHODS = ("ByteTrack", "BoT-SORT")
COLORS = {"ByteTrack": "#b9f36a", "BoT-SORT": "#69baff"}
STATUS = {"agreed":"兩者一致", "pending":"待確認", "accepted":"人工算入", "ignored":"已忽略", "superseded":"校正封存"}


def qimage(frame):
    import cv2
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()


def readable_time(value):
    return datetime.fromisoformat(value).strftime("%m/%d %H:%M:%S") if value else "—"


class Capture(QThread):
    ready = Signal(int, int)
    updated = Signal()
    failed = Signal(str)
    ended = Signal()

    def __init__(self, kind, source):
        super().__init__()
        self.kind, self.source = kind, source
        self.stop_event = threading.Event()
        self.next_event = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.sequence = 0
        self.frame_time = 0.0
        self.analysing = False
        self.cap = None
        self.source_fps = 25.0
        self.recorder=ReviewRecorder()
        self.camera_device=dict(source) if kind=='camera' else None

    def run(self):
        import cv2
        try:
            if self.kind == "camera":
                self.camera_device=resolve_camera(self.camera_device)
                self.cap = cv2.VideoCapture(self.camera_device['index'], self.camera_device['backend'])
                if self.cap.isOpened():
                    current=resolve_camera(self.camera_device)
                    if current['index']!=self.camera_device['index']:
                        raise ValueError('攝影機連接順序剛發生變動，請重新偵測並再次開啟預覽。')
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            elif self.kind == "rtsp":
                if not str(self.source).lower().startswith(("rtsp://", "rtsps://")):
                    self.failed.emit("請填入 rtsp:// 或 rtsps:// 格式的攝影機位址。")
                    return
                self.cap = cv2.VideoCapture(str(self.source), cv2.CAP_FFMPEG,
                    [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,6000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,4000])
            else:
                self.cap = cv2.VideoCapture(str(self.source))
            if not self.cap.isOpened():
                self.failed.emit("無法開啟影像來源。請確認所選攝影機已連接、未被其他程式占用，或檢查檔案與 RTSP 連線。")
                return
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.source_fps = fps if 0.5 <= fps <= 240 else 25.0
            index = 0
            first = True
            last_emit = 0.0
            while not self.stop_event.is_set():
                if self.kind == "file" and not first:
                    if not self.next_event.wait(0.1):
                        continue
                    self.next_event.clear()
                    if self.stop_event.is_set():
                        break
                ok, frame = self.cap.read()
                if not ok:
                    if self.stop_event.is_set():break
                    if self.kind == "file": self.ended.emit()
                    else: self.failed.emit("攝影機畫面中斷，已停止讀取。請重新連接後清點起始人數。")
                    break
                if frame.shape[1] > 1280:
                    frame = cv2.resize(frame, (1280, round(frame.shape[0]*1280/frame.shape[1])))
                tick = index/self.source_fps if self.kind == "file" else time.monotonic()
                self.recorder.add(frame,tick)
                with self.lock:
                    self.latest, self.frame_time = frame, tick
                    self.sequence += 1
                if first:
                    self.ready.emit(frame.shape[1],frame.shape[0])
                if self.kind == "file" or time.monotonic()-last_emit > 0.06:
                    self.updated.emit();last_emit=time.monotonic()
                index += 1;first=False
        except ValueError as exc:self.failed.emit(str(exc))
        except Exception:
            traceback.print_exc()
            self.failed.emit("影像來源發生錯誤，請檢查檔案、攝影機或網路。")
        finally:
            if self.cap is not None:self.cap.release()
            self.recorder.close()
            self.source = None

    def snapshot(self):
        with self.lock:
            return None if self.latest is None else (self.latest.copy(),self.sequence,self.frame_time)

    def stop(self):
        self.stop_event.set();self.next_event.set()


def inference_process(connection,data_dir):
    """Keep native model libraries in their own process and execution thread."""
    if getattr(sys,"stderr",None) is None:
        logs=APP_DIR/"logs";logs.mkdir(exist_ok=True)
        stream=(logs/"辨識紀錄.log").open("a",encoding="utf-8",buffering=1)
        sys.stdout=sys.stderr=stream
    faulthandler.enable(file=sys.stderr,all_threads=True)
    from core import Application
    import numpy as np
    core=Application(data_dir)
    while True:
        try:
            operation,data=connection.recv()
        except EOFError:break
        try:
            if operation == "cameras":result=camera_catalog()
            elif operation=='compute_info':
                engine=core.engine
                result=dict(torch_version=engine.torch.__version__,cuda_runtime=engine.torch.version.cuda,device_type=engine.device_type,model_device=str(next(engine.model.model.parameters()).device),gpu_peak_bytes=engine.torch.cuda.max_memory_allocated(engine.device) if engine.device_type=='cuda' else 0)
            elif operation == "frame":
                frame = np.frombuffer(data["pixels"],dtype=np.uint8).reshape(data["shape"]).copy()
                elapsed = data["elapsed"]
                with core.lock:
                    if not core.active:raise ValueError("辨識已停止，請重新開啟預覽。")
                    core.last_frame_request=time.monotonic()
                    result=core.engine.process(frame, elapsed)
                    core.accept_result(frame,elapsed,result)
                    result.pop("events",None)
                    result["state"]=core.state()
                    result["pixels"]=frame.tobytes();result["shape"]=frame.shape
            elif operation == "shutdown":
                core.stop();result={}
            else:result=core.dispatch(operation,data)
            connection.send((True,result))
        except Exception as exc:
            traceback.print_exc()
            connection.send((False,str(exc)[:1200] or type(exc).__name__))
        if operation=="shutdown":break
    connection.close()


class Inference(QObject):
    completed = Signal(str, object)
    failed = Signal(str, str)

    def __init__(self, data_dir):
        super().__init__();self.data_dir=data_dir;self.process=None;self.connection=None

    def request(self,operation,data):
        import multiprocessing
        if self.process is None:
            context=multiprocessing.get_context("spawn")
            self.connection,child=context.Pipe()
            self.process=context.Process(target=inference_process,args=(child,self.data_dir),daemon=True)
            self.process.start();child.close()
        self.connection.send((operation,data))
        try:ok,result=self.connection.recv()
        except (EOFError,OSError) as exc:
            self.process.join(2)
            raise RuntimeError("辨識程序意外結束，請關閉程式後重新開啟，並查看 logs 的辨識紀錄。") from exc
        if operation=="shutdown":
            self.process.join(5);self.connection.close()
        if not ok:raise ValueError(result)
        return result

    @Slot(str, object)
    def execute(self, operation, data):
        try:self.completed.emit(operation,self.request(operation,data))
        except Exception as exc:
            traceback.print_exc();self.failed.emit(operation,str(exc)[:1200] or type(exc).__name__)


class ReviewTargetWorker(QThread):
    ready=Signal(object)
    def __init__(self,path,contact_at,contact,parent=None):
        super().__init__(parent);self.path=path;self.contact_at=contact_at;self.contact=dict(contact);self.cancel=threading.Event()
    def stop(self):self.cancel.set()
    def run(self):
        import multiprocessing
        from review_target import overlay_process
        output=self.path.with_suffix('.review-target.json')
        try:
            if output.is_file():self.ready.emit(json.loads(output.read_text(encoding='utf8')));return
            context=multiprocessing.get_context('spawn');parent,child=context.Pipe()
            process=context.Process(target=overlay_process,args=(child,str(self.path),self.contact_at,self.contact,str(output)),daemon=True)
            process.start();child.close()
            try:
                while not self.cancel.is_set():
                    if parent.poll(.1):
                        ok,result=parent.recv();self.ready.emit(result if ok else dict(status='error',samples=[],note='無法定位舊短片人員，請搭配截圖確認。'));break
                    if not process.is_alive():break
            finally:
                if process.is_alive():process.terminate()
                process.join(3);parent.close()
        except Exception: self.ready.emit(dict(status='error',samples=[],note='無法定位舊短片人員，請搭配截圖確認。'))


class ReviewPlayer(QWidget):
    """Local MP4 playback inside the application, without external players."""
    annotation_ready=Signal(str)
    def __init__(self,path,contact_at,parent=None,target_samples=None):
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT)<1:
            cap.release();raise ValueError('短片檔案無法讀取或已損毀，請搭配保存截圖查核。')
        super().__init__(parent);self.cap=cap;self.finished_playing=False
        self.target_samples=target_samples or [];self.current_frame=None
        self.fps=self.cap.get(cv2.CAP_PROP_FPS) or 15;self.total=max(1,int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        layout=QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
        self.picture=QLabel();self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter);self.picture.setMinimumHeight(220);layout.addWidget(self.picture,1)
        controls=QHBoxLayout();self.play=QPushButton("播放");self.play.clicked.connect(self.toggle);controls.addWidget(self.play)
        self.from_start=QPushButton('從頭播放');self.from_start.clicked.connect(self.replay_from_start);controls.addWidget(self.from_start)
        self.slider=QSlider(Qt.Orientation.Horizontal);self.slider.setRange(0,self.total-1);self.slider.sliderPressed.connect(self.pause);self.slider.sliderReleased.connect(self.seek);controls.addWidget(self.slider,1)
        self.clock=QLabel();controls.addWidget(self.clock);layout.addLayout(controls)
        layout.addWidget(QLabel(f"已定位第 {contact_at:.1f} 秒的過線時刻；按「從頭播放」查看前後影像。"))
        self.timer=QTimer(self);self.timer.setInterval(max(15,round(1000/self.fps)));self.timer.timeout.connect(self.advance)
        self.slider.setValue(min(self.total-1,max(0,round(contact_at*self.fps))));self.seek()

    def advance(self):
        ok,frame=self.cap.read()
        if not ok:self.pause();self.finished_playing=True;self.play.setText("重播");return
        index=max(0,int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))-1);self.slider.setValue(index)
        self.current_frame=frame;self.show_frame(index)
        self.clock.setText(f"{index/self.fps:.1f} / {self.total/self.fps:.1f} 秒")

    def show_frame(self,index):
        if self.current_frame is None:return
        from review_target import box_at,draw_target
        frame=draw_target(self.current_frame.copy(),box_at(self.target_samples,index/self.fps))
        self.picture.setPixmap(QPixmap.fromImage(qimage(frame)).scaled(640,345,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))

    def set_targets(self,samples):
        self.target_samples=samples;self.show_frame(self.slider.value())

    @Slot(object)
    def apply_targets(self,result):
        self.set_targets(result.get('samples',[]));self.annotation_ready.emit(result.get('note',''))

    def toggle(self):
        if self.timer.isActive():self.pause();return
        if self.finished_playing:self.cap.set(cv2.CAP_PROP_POS_FRAMES,0);self.finished_playing=False
        self.timer.start();self.play.setText("暫停")

    def pause(self):self.timer.stop();self.play.setText("播放")
    def replay_from_start(self):
        self.pause();self.cap.set(cv2.CAP_PROP_POS_FRAMES,0);self.finished_playing=False;self.advance();self.timer.start();self.play.setText('暫停')
    def seek(self):self.cap.set(cv2.CAP_PROP_POS_FRAMES,self.slider.value());self.finished_playing=False;self.advance()
    def release(self):self.timer.stop();self.cap.release()


class CameraView(QWidget):
    gate_changed = Signal()
    hint = Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(440,300)
        self.image=None;self.points=[];self.boxes={};self.trails={}
        self.point_mode=False;self.scene=PointScene();self.summary=None;self.flashes=[]
        self.session_id=None;self.seen_events=set();self.seen_contacts=set();self.pending_contacts=0
        self.editing=False;self.width_px=640;self.height_px=360;self.direction="up"
        self.banner="尚未連接攝影機"
        self.setAccessibleName("影像預覽與手動門線設定")
        self.animation=QTimer(self);self.animation.timeout.connect(self.animate);self.animation.start(33)

    def frame_rect(self):
        scale=min(self.width()/self.width_px,self.height()/self.height_px)
        w,h=self.width_px*scale,self.height_px*scale
        return QRectF((self.width()-w)/2,(self.height()-h)/2,w,h)

    def set_image(self, image, boxes=None, elapsed=0):
        self.image=image;self.width_px=image.width();self.height_px=image.height()
        if boxes is not None:
            self.boxes=boxes
            self.scene.update(boxes,elapsed)
        self.update()

    def reset_tracking(self):
        self.boxes={};self.trails={};self.scene=PointScene();self.flashes=[]

    def set_state(self,state):
        session=state["session"];self.summary=state["summary"]
        events=state["events"]
        keys={(event["id"],event["status"]) for event in events}
        contacts=session.get("contacts",[]);self.pending_contacts=sum(item["status"]=="pending" for item in contacts)
        if self.session_id!=session["id"]:
            self.session_id=session["id"];self.seen_events=keys;self.flashes=[];self.seen_contacts={item["id"] for item in contacts}
        elif session["status"]=="active":
            for event in events:
                if (event["id"],event["status"]) not in self.seen_events and event["status"] in ("agreed","accepted"):
                    sources=event["sources"]
                    if sources:self.flashes.append(dict(x=sum(s["x"] for s in sources)/len(sources),y=sum(s["y"] for s in sources)/len(sources),direction=event["direction"],at=time.monotonic()))
            self.seen_events=keys
        if session["status"]=="active":
            for item in contacts:
                if item["id"] not in self.seen_contacts:self.flashes.append(dict(x=item["x"],y=item["y"],direction="CONTACT",at=time.monotonic()))
        self.seen_contacts={item["id"] for item in contacts}
        self.update()

    def animate(self):
        if not self.flashes and not self.pending_contacts and not self.scene.is_animating():return
        self.flashes=[item for item in self.flashes if time.monotonic()-item["at"]<2]
        self.update()

    def clear_gate(self):
        self.points=[];self.point_mode=False;self.gate_changed.emit();self.update()

    def mousePressEvent(self,event):
        if not self.editing or self.image is None or len(self.points)==2:return
        r=self.frame_rect();p=event.position()
        if not r.contains(p):return
        x=round((p.x()-r.x())*self.width_px/r.width())
        band=max(1,round(self.height_px*.01))
        y=max(band+1,min(self.height_px-band-2,round((p.y()-r.y())*self.height_px/r.height())))
        self.points.append((max(0,min(self.width_px-1,x)),y))
        if len(self.points)==2:
            self.points.sort()
            if self.points[1][0]-self.points[0][0]<2:
                self.points=[];self.hint.emit("兩端點需要水平距離，請重新選取。")
        self.gate_changed.emit();self.update()

    def map_point(self,x,y):
        rect=self.frame_rect()
        return QPointF(rect.x()+x*rect.width()/self.width_px,rect.y()+y*rect.height()/self.height_px)

    def draw_gate(self,painter,glowing=False):
        if len(self.points)==2:
            a,b=[self.map_point(*point) for point in self.points]
            if glowing:
                for width,alpha in [(20,9),(12,18),(7,35)]:
                    painter.setPen(QPen(QColor(129,207,255,alpha),width));painter.drawLine(a,b)
            painter.setPen(QPen(QColor("#d8edff"),3 if glowing else 2));painter.drawLine(a,b)
            painter.setFont(QFont("Microsoft JhengHei",10,QFont.Weight.DemiBold))
            upper="↑ 進入" if self.direction=="up" else "↑ 離開"
            lower="↓ 離開" if self.direction=="up" else "↓ 進入"
            painter.setPen(QColor("#34dfaa" if self.direction=="up" else "#ffac55"));painter.drawText(a+QPointF(8,-13),upper)
            if glowing:
                painter.setPen(QColor("#ffac55" if self.direction=="up" else "#34dfaa"));painter.drawText(a+QPointF(8,25),lower)
        painter.setPen(QPen(QColor("#e5f3ff"),5))
        for point in self.points:painter.drawPoint(self.map_point(*point))

    @staticmethod
    def dot_color(paired):
        return QColor("#34dfaa" if paired else "#77c8ff")

    def draw_points(self,painter):
        displayed=self.scene.display_people();locations={p['key']:p for p in displayed}
        size=(self.width(),self.height())
        if getattr(self,'grid_size',None)!=size:
            self.grid_size=size;self.grid_points=[QPointF(x,y) for x in range(18,self.width(),36) for y in range(18,self.height(),36)]
        painter.setPen(QColor('#132633'));painter.drawPoints(self.grid_points)
        painter.save();painter.setClipRect(self.frame_rect())
        for key,trail in self.scene.trails.items():
            for a,b in zip(trail,trail[1:]):
                if b[2]-a[2]>.7:continue
                color=self.dot_color(b[3])
                faded=QColor(color);faded.setAlpha(round(30+110*max(0,1-(self.scene.elapsed-b[2])/3)))
                end=locations.get(key) if b is trail[-1] else None
                painter.setPen(QPen(faded,1.6));painter.drawLine(self.map_point(a[0],a[1]),self.map_point(end['x'],end['y']) if end else self.map_point(b[0],b[1]))
        self.draw_gate(painter,True)
        for person in displayed:
            point=self.map_point(person["x"],person["y"]);color=self.dot_color(person["paired"])
            painter.setPen(Qt.PenStyle.NoPen)
            for radius,alpha in [(14,8),(10,18),(7,45)]:
                glow=QColor(color);glow.setAlpha(alpha);painter.setBrush(glow);painter.drawEllipse(point,radius,radius)
            painter.setPen(QPen(color,1.8));painter.setBrush(color);painter.drawEllipse(point,4.2,4.2)
        for item in self.flashes:
            phase=min(1,(time.monotonic()-item["at"])/2);color=QColor("#77c8ff" if item["direction"]=="CONTACT" else "#34dfaa" if item["direction"]=="IN" else "#ffac55");color.setAlpha(round(240*(1-phase)))
            point=self.map_point(item["x"],item["y"]);painter.setBrush(Qt.BrushStyle.NoBrush);painter.setPen(QPen(color,2));painter.drawEllipse(point,9+18*phase,9+18*phase)
            painter.setFont(QFont("Segoe UI",12,QFont.Weight.Bold));painter.drawText(point+QPointF(14,-12),"!" if item["direction"]=="CONTACT" else "+1" if item["direction"]=="IN" else "−1")
        painter.restore()

    def draw_inset(self,painter):
        aspect=self.width_px/self.height_px
        height=min(self.height()*.34,260/aspect,self.width()*.32/aspect)
        width=height*aspect
        image_rect=QRectF(self.width()-width-12,self.height()-height-12,width,height)
        header=QRectF(image_rect.x(),image_rect.y()-22,width,22)
        painter.fillRect(header,QColor("#1a2734"));painter.drawImage(image_rect,self.image)
        painter.save();painter.setClipRect(image_rect)
        sx,sy=width/self.width_px,height/self.height_px
        font=QFont("Segoe UI");font.setPixelSize(7);painter.setFont(font)
        for method,rows in self.boxes.items():
            painter.setPen(QPen(QColor(COLORS[method]),.9));painter.setBrush(Qt.BrushStyle.NoBrush)
            for row in rows:
                x1,y1,x2,y2=row["box"];pad=1.5 if method=="BoT-SORT" else 0
                left,top=image_rect.x()+x1*sx,image_rect.y()+y1*sy
                painter.drawRect(QRectF(left-pad,top-pad,(x2-x1)*sx+pad*2,(y2-y1)*sy+pad*2))
                painter.drawText(QPointF(left,max(image_rect.y()+8,top-2-(8 if method=="BoT-SORT" else 0))),f"{'BT' if method=='ByteTrack' else 'BS'} {row['id']}")
        if len(self.points)==2:
            painter.setPen(QPen(QColor("#e0efff"),1,Qt.PenStyle.DashLine))
            a,b=self.points;painter.drawLine(QPointF(image_rect.x()+a[0]*sx,image_rect.y()+a[1]*sy),QPointF(image_rect.x()+b[0]*sx,image_rect.y()+b[1]*sy))
        painter.restore();painter.setBrush(Qt.BrushStyle.NoBrush);painter.setPen(QPen(QColor("#4d657b"),1));painter.drawRect(header.united(image_rect))
        painter.setFont(QFont("Microsoft JhengHei",8));painter.setPen(QColor("#dce9f4"));painter.drawText(QPointF(header.x()+8,header.y()+15),"原始影像")

    def paintEvent(self,event):
        painter=QPainter(self);painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(),QColor("#05090e"))
        if self.image is None:
            painter.setPen(QColor("#94a5b6"));painter.setFont(QFont("Microsoft JhengHei",13))
            painter.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"開啟預覽後，在畫面點選兩個門線端點\nUSB／內建攝影機 · RTSP · 影片檔案")
            return
        if self.point_mode:
            self.draw_points(painter);self.draw_inset(painter)
            if self.summary:
                painter.fillRect(QRectF(12,self.height()-40,min(430,self.width()*.62),30),QColor(5,9,14,225))
                available=self.width()-min(self.height()*.34*self.width_px/self.height_px,260,self.width()*.32)-40
                painter.setFont(QFont("Microsoft JhengHei",10 if available>=280 else 8,QFont.Weight.DemiBold))
                x=20;spacing=min(92,available/3)
                for text,color in [(f"進入 {self.summary['in_count']}","#34dfaa"),(f"離開 {self.summary['out_count']}","#ffac55"),(f"在場 {self.summary['occupancy']}","#e3edf5")]:
                    painter.setPen(QColor(color));painter.drawText(QPointF(x,self.height()-19),text);x+=spacing
        else:
            painter.drawImage(self.frame_rect(),self.image);self.draw_gate(painter)
        painter.fillRect(12,12,min(500,self.width()-24),27,QColor(8,16,24,220))
        painter.setFont(QFont("Microsoft JhengHei",9));painter.setPen(QColor("#d3e1ef"));painter.drawText(20,31,self.banner)
        if self.point_mode and self.pending_contacts:
            import math
            alpha=round(175+70*(1+math.sin(time.monotonic()*4))/2)
            painter.setBrush(Qt.BrushStyle.NoBrush);painter.setPen(QPen(QColor(119,200,255,alpha),4));painter.drawRect(QRectF(2,2,self.width()-4,self.height()-4))
            area=QRectF(12,46,min(555,self.width()-24),33);painter.fillRect(area,QColor("#123c5b"));painter.setPen(QPen(QColor("#77c8ff"),1));painter.drawRect(area)
            painter.setFont(QFont("Microsoft JhengHei",10,QFont.Weight.Bold));painter.drawText(area.adjusted(10,0,-6,0),Qt.AlignmentFlag.AlignVCenter,f"！藍點觸線，請至下方人工查核（{self.pending_contacts} 筆）")


STYLE = """
QWidget {background:#0b1016;color:#eaf1f8;font-family:'Microsoft JhengHei','Segoe UI';font-size:12px;}
QMainWindow {background:#0b1016;} QGroupBox {background:#131c26;border:1px solid #2a3847;border-radius:9px;margin-top:12px;padding:14px 10px 10px;}
QGroupBox::title {subcontrol-origin:margin;left:12px;padding:0 7px;color:#cddbea;font-size:13px;}
QLineEdit,QComboBox,QSpinBox,QTimeEdit {background:#0b131c;border:1px solid #34485c;border-radius:5px;padding:7px;min-height:21px;selection-background-color:#496989;}
QLineEdit:focus,QComboBox:focus,QSpinBox:focus,QTimeEdit:focus {border-color:#79bcff;} QComboBox::drop-down{width:20px;}
QPushButton {background:#213246;border:1px solid #3d5873;border-radius:6px;padding:8px 13px;min-height:21px;}
QPushButton:hover {background:#2d4661;} QPushButton:disabled {color:#5c6b7a;background:#18212b;border-color:#2b3745;}
QPushButton#startButton {background:#b9f36a;color:#15200e;border-color:#b9f36a;font-weight:600;} QPushButton#startButton:disabled{background:#33472b;color:#7b9569;border-color:#33472b;}
QPushButton#stopButton {background:#3a2027;color:#ffb1ab;border-color:#78414b;}
QLabel#brand {font-size:22px;font-weight:600;letter-spacing:2px;} QLabel#subtitle {color:#91a4b7;}
QLabel#occupancy {font-size:70px;font-weight:500;color:#eaf5df;} QLabel#range {color:#b9f36a;}
QLabel#message {background:#15283c;color:#d5e7fa;border:1px solid #355271;border-radius:6px;padding:10px;}
QLabel#warning {background:#321c23;color:#ffb7ad;border:1px solid #704049;border-radius:6px;padding:9px;}
QLabel#miniValue {font-size:28px;font-weight:500;} QProgressBar{border:0;background:#273541;max-height:5px;border-radius:2px;}QProgressBar::chunk{background:#b9f36a;border-radius:2px;}
QTabWidget::pane {border:1px solid #2b3a49;border-radius:7px;padding:8px;}QTabBar::tab{background:#121c27;padding:10px 18px;color:#9eafc0;}QTabBar::tab:selected{color:#eaf1f8;background:#24364a;}
QTableWidget,QListWidget{background:#101923;alternate-background-color:#172330;border:1px solid #2b3a49;gridline-color:#2b3a49;selection-background-color:#294361;}
QHeaderView::section {background:#1b2a3a;color:#aabdd0;padding:8px;border:0;}QScrollArea{border:0;}QScrollBar:vertical{background:#111a24;width:10px;}QScrollBar::handle:vertical{background:#3b5168;min-height:30px;border-radius:5px;}
"""


class MainWindow(QMainWindow):
    command = Signal(str, object)

    def __init__(self,data_dir):
        super().__init__()
        self.data_dir=data_dir;self.capture=None;self.retired=[];self.active=False;self.starting=False
        self.pending=0;self.frame_pending=False;self.last_sequence=-1;self.start_mono=0;self.state=None
        self.closing=False;self.shutdown_done=False;self.previous_frame_wall=None;self.event_signature=None
        self.last_failure=None
        self.contact_signature=None;self.contact_session=None;self.contact_count=0;self.reviewing_contact=None
        self.recording_capture=None;self.recording_session=None;self.clip_requested=set()
        self.review_workers=[]
        self.camera_preferences=CameraPreferences(APP_DIR/'設定'/'camera.json')
        self.camera_devices=[];self.camera_scanning=False;self.camera_scan_requested=False
        self.setWindowTitle("工地人流｜FlowGate 本機辨識")
        self.resize(1320,930);self.setMinimumSize(1060,760)
        if (RESOURCE_DIR/"resources/app.ico").exists():self.setWindowIcon(QIcon(str(RESOURCE_DIR/"resources/app.ico")))
        self.build_ui()
        self.worker_thread=QThread(self);self.worker=Inference(data_dir);self.worker.moveToThread(self.worker_thread)
        self.command.connect(self.worker.execute);self.worker.completed.connect(self.on_result);self.worker.failed.connect(self.on_error)
        self.worker_thread.finished.connect(self.worker.deleteLater);self.worker_thread.start()
        self.tick=QTimer(self);self.tick.timeout.connect(self.request_frame);self.tick.start(33)
        self.poll=QTimer(self);self.poll.timeout.connect(self.poll_state);self.poll.start(1500)
        self.clock_timer=QTimer(self);self.clock_timer.timeout.connect(self.update_clock);self.clock_timer.start(1000)
        self.update_clock();self.update_buttons()
        self.camera_timer=QTimer(self);self.camera_timer.timeout.connect(self.refresh_cameras);self.camera_timer.start(3000)
        QTimer.singleShot(0,lambda:self.refresh_cameras(True))

    def build_ui(self):
        root=QWidget();layout=QVBoxLayout(root);layout.setContentsMargins(22,16,22,16);layout.setSpacing(11)
        head=QHBoxLayout();brand=QLabel("FLOWGATE　工地人流");brand.setObjectName("brand");head.addWidget(brand)
        head.addStretch();self.device_label=QLabel("本機運算 · 模型尚未載入");head.addWidget(self.device_label)
        self.clock=QLabel();head.addWidget(self.clock);layout.addLayout(head)
        subtitle=QLabel("YOLO11m 偵測 → ByteTrack ＋ BoT-SORT → 門線判定 → 人流核對");subtitle.setObjectName("subtitle");layout.addWidget(subtitle)
        self.message=QLabel("先開啟預覽，在畫面選兩個門線端點，再輸入起始人數開始辨識。");self.message.setObjectName("message");self.message.setWordWrap(True);layout.addWidget(self.message)
        self.warning=QLabel();self.warning.setObjectName("warning");self.warning.setWordWrap(True);self.warning.hide();layout.addWidget(self.warning)
        split=QSplitter(Qt.Orientation.Horizontal);left=QWidget();ll=QVBoxLayout(left);ll.setContentsMargins(0,0,0,0)
        self.view=CameraView();self.view.gate_changed.connect(self.gate_changed);self.view.hint.connect(self.show_message);ll.addWidget(self.view,1)
        row=QHBoxLayout();row.addWidget(QLabel('<span style="color:#34dfaa">● 兩個追蹤器皆辨識</span>　<span style="color:#77c8ff">● 單一追蹤器辨識</span>'));row.addStretch();self.clear_button=QPushButton("重畫門線");self.clear_button.clicked.connect(self.view.clear_gate);row.addWidget(self.clear_button);ll.addLayout(row)
        self.gate_label=QLabel("門線尚未設定");self.gate_label.setObjectName("subtitle");ll.addWidget(self.gate_label)
        self.contact_button=QPushButton("↓ 人工查核：尚無藍點觸線提醒");self.contact_button.clicked.connect(self.jump_to_contacts);ll.addWidget(self.contact_button)
        self.settings=QGroupBox("開始前設定");grid=QGridLayout(self.settings)
        self.source=QComboBox();self.source.addItems(["USB／內建攝影機","網路攝影機 RTSP","影片檔案"]);self.source.currentIndexChanged.connect(self.source_changed)
        self.camera=QComboBox();self.camera.addItem("正在偵測攝影機…",None);self.camera.setMinimumContentsLength(12);self.camera.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon);self.camera.currentIndexChanged.connect(self.camera_changed)
        self.camera_refresh=QPushButton("重新偵測");self.camera_refresh.clicked.connect(lambda:self.refresh_cameras(True))
        self.address=QLineEdit();self.address.setEchoMode(QLineEdit.EchoMode.Password);self.address.setPlaceholderText("rtsp://帳號:密碼@位址/串流")
        self.path=QLineEdit();self.path.setReadOnly(True);self.path.setPlaceholderText("選擇要實際辨識的影片")
        self.browse=QPushButton("選擇影片…");self.browse.clicked.connect(self.choose_video)
        self.source_input=QWidget();inputs=QHBoxLayout(self.source_input);inputs.setContentsMargins(0,0,0,0);inputs.addWidget(self.camera,1);inputs.addWidget(self.camera_refresh);inputs.addWidget(self.address,1);inputs.addWidget(self.path,1);inputs.addWidget(self.browse)
        self.address.hide();self.path.hide();self.browse.hide()
        self.initial=QLineEdit();self.initial.setPlaceholderText("請輸入已清點的人數（可為 0）");self.initial.setValidator(QIntValidator(0,100000,self))
        self.capacity=QSpinBox();self.capacity.setRange(1,100000);self.capacity.setValue(35)
        self.direction=QComboBox();self.direction.addItems(["從門線下側 → 上側算進入","從門線上側 → 下側算進入"]);self.direction.currentIndexChanged.connect(self.direction_changed)
        self.quality=QComboBox();self.quality.addItems(["標準（沿用原成果）","效能優先（需重新驗證計數）"])
        self.closing_time=QTimeEdit(QTime(17,0));self.closing_time.setDisplayFormat("HH:mm")
        self.operator=QLineEdit();self.operator.setPlaceholderText("姓名或值班代號")
        entries=[("影像來源",self.source),("攝影機／位址／檔案",self.source_input),("起始場內人數",self.initial),("人數上限",self.capacity),("進入方向",self.direction),("辨識模式",self.quality),("收工時間（台北）",self.closing_time),("操作人員",self.operator)]
        for i,(text,widget) in enumerate(entries):
            row=(i//2)*2;col=i%2;grid.addWidget(QLabel(text),row,col);grid.addWidget(widget,row+1,col)
        ll.addWidget(self.settings)
        actions=QHBoxLayout();self.preview_button=QPushButton("① 開啟預覽");self.preview_button.clicked.connect(self.toggle_preview)
        self.start_button=QPushButton("② 確認門線並開始");self.start_button.setObjectName("startButton");self.start_button.clicked.connect(self.start_analysis)
        self.stop_button=QPushButton("停止辨識");self.stop_button.setObjectName("stopButton");self.stop_button.clicked.connect(self.stop_analysis)
        actions.addWidget(self.preview_button);actions.addWidget(self.start_button);actions.addWidget(self.stop_button);ll.addLayout(actions)
        right=QWidget();rl=QVBoxLayout(right);rl.setContentsMargins(8,0,0,0)
        occ=QGroupBox("目前場內人數");ol=QVBoxLayout(occ);self.occupancy=QLabel("—");self.occupancy.setObjectName("occupancy");ol.addWidget(self.occupancy)
        self.range_label=QLabel("等待起始人數");self.range_label.setObjectName("range");ol.addWidget(self.range_label)
        self.limit_label=QLabel("人數上限 35");ol.addWidget(self.limit_label)
        self.meter=QProgressBar();self.meter.setRange(0,100);self.meter.setTextVisible(False);self.meter.setValue(0);ol.addWidget(self.meter)
        self.count_note=QLabel("估算值，請搭配現場清點使用。");self.count_note.setWordWrap(True);ol.addWidget(self.count_note);rl.addWidget(occ)
        minis=QGridLayout();self.mini={}
        for i,(key,label) in enumerate([("in_count","確認進入"),("out_count","確認離開"),("pending","待人工確認"),("agreement","事件一致率")]):
            group=QGroupBox(label);vl=QVBoxLayout(group);value=QLabel("—");value.setObjectName("miniValue");vl.addWidget(value);self.mini[key]=value;minis.addWidget(group,i//2,i%2)
        rl.addLayout(minis)
        events_group=QGroupBox("最近事件");el=QVBoxLayout(events_group);self.events=QTableWidget(0,5);self.events.setHorizontalHeaderLabels(["時間／方向","來源 ID","狀態","影片","核對"])
        self.events.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);self.events.horizontalHeader().setStretchLastSection(True);self.events.verticalHeader().hide();self.events.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);self.events.setMinimumHeight(190);self.events.setAlternatingRowColors(True);el.addWidget(self.events);rl.addWidget(events_group,1)
        split.addWidget(left);split.addWidget(right);split.setSizes([830,440]);layout.addWidget(split,1)
        self.tabs=QTabWidget();self.tabs.setMaximumHeight(235)
        checks=QWidget();cl=QVBoxLayout(checks)
        note=QLabel("藍點碰到門線會保留前後各 5 秒短片與截圖，請逐筆查核。觸線提醒不會直接計入進出人數。");note.setWordWrap(True);cl.addWidget(note)
        self.contact_table=QTableWidget(0,6);self.contact_table.setHorizontalHeaderLabels(["時間","追蹤器 / ID","狀態","前後 5 秒短片","查核結論","影像查核"])
        self.contact_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents);self.contact_table.horizontalHeader().setStretchLastSection(True);self.contact_table.verticalHeader().hide();self.contact_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers);self.contact_table.setMinimumHeight(120);self.contact_table.setAlternatingRowColors(True);cl.addWidget(self.contact_table)
        self.contacts_tab=self.tabs.addTab(checks,"人工查核")
        em=QWidget();eml=QHBoxLayout(em);text=QLabel("緊急時留存場內估算、可能範圍與最後更新時間。\n這不是實名名冊，仍需現場確認。");text.setWordWrap(True);eml.addWidget(text,1);self.emergency_button=QPushButton("啟動緊急清點");self.emergency_button.clicked.connect(lambda:self.enqueue("emergency"));eml.addWidget(self.emergency_button);self.tabs.addTab(em,"緊急清點")
        notices=QWidget();nl=QVBoxLayout(notices);self.notices=QLabel("收工與人數上限通知會保存在本機紀錄。Telegram 尚未串接。");self.notices.setWordWrap(True);nl.addWidget(self.notices);self.tabs.addTab(notices,"收工警示")
        daily=QWidget();dl=QVBoxLayout(daily);self.summary=QLabel("尚無工作階段");dl.addWidget(self.summary);self.hourly=QLabel();self.hourly.setWordWrap(True);dl.addWidget(self.hourly);buttons=QHBoxLayout()
        for text,fn in [("匯出事件 CSV",lambda:self.enqueue("export",{"format":"csv"})),("匯出完整 JSON",lambda:self.enqueue("export",{"format":"json"})),("開啟歷史紀錄",lambda:self.enqueue("history")),("開啟紀錄資料夾",self.open_records)]:
            b=QPushButton(text);b.clicked.connect(fn);buttons.addWidget(b)
        dl.addLayout(buttons);self.tabs.addTab(daily,"出工日報")
        system=QWidget();sl=QVBoxLayout(system);self.system_info=QLabel("攝影機尚未啟動 · 所有辨識都在本機執行");self.system_info.setWordWrap(True);sl.addWidget(self.system_info)
        self.audit_info=QLabel("尚無人工操作紀錄");self.audit_info.setWordWrap(True);sl.addWidget(self.audit_info)
        self.calibrate_button=QPushButton("依現場清點校正人數…");self.calibrate_button.clicked.connect(self.calibrate);sl.addWidget(self.calibrate_button);self.tabs.addTab(system,"系統自檢與校正")
        layout.addWidget(self.tabs)
        footer=QLabel("本機桌面版 · 藍點觸線保留前後各 5 秒短片 · 一致率不等於準確率 · 不儲存完整錄影");footer.setObjectName("subtitle");layout.addWidget(footer)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(root);self.setCentralWidget(scroll)

    def update_clock(self):self.clock.setText(datetime.now(ZoneInfo("Asia/Taipei")).strftime("%H:%M:%S"))
    def jump_to_contacts(self):
        self.tabs.setCurrentIndex(self.contacts_tab);self.centralWidget().ensureWidgetVisible(self.tabs,0,20)
    def show_message(self,text,error=False):
        self.message.setText(text)
        self.message.setStyleSheet("background:#351e27;border-color:#82434c;color:#ffb4af" if error else "")

    def enqueue(self,operation,data=None):
        if self.closing and operation!="shutdown":return
        payload=dict(data or {})
        if operation=="export":self.export_format=payload.pop("format","json")
        self.pending+=1;self.command.emit(operation,payload)

    def poll_state(self):
        if self.pending==0 and not self.closing:self.enqueue("state")

    def refresh_cameras(self,requested=False):
        if self.closing or self.active or self.starting or self.camera_scanning:return
        if self.pending:
            if requested:QTimer.singleShot(250,lambda:self.refresh_cameras(True))
            return
        self.camera_scanning=True;self.camera_scan_requested=bool(requested);self.camera_refresh.setEnabled(False)
        self.enqueue('cameras')

    def apply_cameras(self,devices):
        self.camera_scanning=False;self.camera_refresh.setEnabled(True)
        selected=self.camera.currentData();current_id=selected.get('id') if selected else None
        chosen=selected_device_id(devices,current_id,self.camera_preferences.value)
        changed=devices!=self.camera_devices
        lost=selected is not None and chosen!=current_id
        if lost and self.capture and self.capture.kind=='camera':self.close_preview()
        if changed or self.camera.currentData() is None:
            self.camera.blockSignals(True);self.camera.clear()
            if not devices:self.camera.addItem('未偵測到攝影機，請連接後重新偵測',None)
            elif chosen is None:
                name=self.camera_preferences.value.get('name','上次所選鏡頭')
                self.camera.addItem(f'請重新選擇：{name} 未連接或需確認',None)
            for device in devices:self.camera.addItem(device['label'],device)
            for index in range(self.camera.count()):
                item=self.camera.itemData(index)
                if item and item['id']==chosen:self.camera.setCurrentIndex(index);break
            self.camera.blockSignals(False)
        self.camera_devices=devices
        device=self.camera.currentData();self.camera.setToolTip(device['name'] if device else self.camera.currentText())
        if self.source.currentIndex()==0 and (self.camera_scan_requested or changed or lost):
            if device:
                remembered=device['id']==self.camera_preferences.value.get('id')
                self.show_message(('已選回上次攝影機：' if remembered else '已偵測到攝影機：')+device['name']+'。按「開啟預覽」確認畫面。')
            elif devices:self.show_message('上次選擇的攝影機目前未連接或無法唯一識別，請重新選擇並預覽確認。',True)
            else:self.show_message('未偵測到攝影機。請連接鏡頭後按「重新偵測」；也可改用 RTSP 或影片檔案。',True)
        self.update_buttons()

    def remember_camera(self,device):
        try:self.camera_preferences.remember(device)
        except OSError:self.show_message('鏡頭已選擇，但無法儲存上次選擇，請確認「設定」資料夾可寫入。',True)

    def camera_changed(self):
        device=self.camera.currentData()
        if not device:return
        self.remember_camera(device);self.camera.setToolTip(device['name'])
        if self.source.currentIndex()==0 and not self.active and not self.starting:
            self.close_preview();self.show_message('已選擇「'+device['name']+'」，按「開啟預覽」確認是哪一支鏡頭。')

    def close_preview(self):
        self.close_capture();self.view.image=None;self.view.editing=False;self.view.clear_gate();self.view.reset_tracking();self.view.update();self.update_buttons()

    def toggle_preview(self):
        if self.capture and not self.active and not self.starting:
            self.close_preview();self.show_message('已關閉預覽，攝影機已釋放。')
        else:self.open_preview()

    def source_changed(self):
        i=self.source.currentIndex();self.camera.setVisible(i==0);self.camera_refresh.setVisible(i==0);self.address.setVisible(i==1);self.path.setVisible(i==2);self.browse.setVisible(i==2)
        self.close_capture();self.view.editing=False;self.view.clear_gate();self.show_message("影像來源已變更，請重新開啟預覽。")

    def direction_changed(self):self.view.direction="up" if self.direction.currentIndex()==0 else "down";self.view.update()
    def choose_video(self):
        path,_=QFileDialog.getOpenFileName(self,"選擇辨識影片","","影片 (*.mp4 *.avi *.mov *.mkv *.webm);;所有檔案 (*)")
        if path:self.path.setText(path)

    def close_capture(self):
        if self.capture:
            old=self.capture;self.capture=None;old.stop();old.wait(1500)
            self.retired.append(old)
            if not self.frame_pending and self.recording_capture is not old:old.recorder.discard_buffer()

    def open_preview(self):
        if self.active or self.starting:return
        self.close_capture();kind=("camera","rtsp","file")[self.source.currentIndex()]
        self.last_failure=None
        source=self.camera.currentData() if kind=="camera" else self.address.text().strip() if kind=="rtsp" else self.path.text()
        if kind=='camera' and source is None:self.show_message('請先連接攝影機並按「重新偵測」，再選擇實際鏡頭名稱。',True);return
        if kind!="camera" and not source:self.show_message("請先填入 RTSP 位址或選擇影片。",True);return
        self.view.clear_gate();self.view.reset_tracking();self.view.summary=None;self.view.editing=False
        self.capture=Capture(kind,source);self.capture.ready.connect(self.on_ready);self.capture.updated.connect(self.on_preview);self.capture.failed.connect(self.capture_error);self.capture.ended.connect(self.source_ended);self.capture.start()
        self.preview_button.setEnabled(False);self.show_message("正在連接影像來源…")

    def on_ready(self,width,height):
        if not self.capture:return
        self.view.width_px=width;self.view.height_px=height;self.view.editing=True;self.view.banner=f"預覽中 · 尚未計數 · {width} × {height}"
        name=''
        if self.capture.kind=='camera':
            device=self.capture.camera_device;self.remember_camera(device);name='「'+device['name']+'」'
            self.view.banner=f"預覽中 · {device['name']} · {width} × {height}"
        self.address.clear();self.show_message("已開啟"+name+"預覽。請確認畫面，再點選兩個門線端點並填入起始人數與操作人員。");self.on_preview();self.update_buttons()

    def on_preview(self):
        if not self.capture:return
        if self.active:
            self.request_frame();return
        snap=self.capture.snapshot()
        if snap:self.view.set_image(qimage(snap[0]))

    def gate_changed(self):
        pts=self.view.points
        self.gate_label.setText(f"門線：{pts[0]} → {pts[1]}，只計端點間的跨越。" if len(pts)==2 else "請點選第二個端點。" if pts else "門線尚未設定")
        self.update_buttons()

    def update_buttons(self):
        ready=self.capture is not None and self.capture.latest is not None
        self.preview_button.setText('關閉預覽' if self.capture else '① 開啟預覽')
        self.preview_button.setEnabled(not self.active and not self.starting and (self.source.currentIndex()!=0 or self.camera.currentData() is not None))
        self.start_button.setEnabled(ready and len(self.view.points)==2 and not self.active and not self.starting)
        self.stop_button.setEnabled(self.active or self.starting)
        self.clear_button.setEnabled(ready and not self.active and not self.starting)
        self.settings.setEnabled(not self.active and not self.starting)
        has=bool(self.state and self.state.get("session"));self.emergency_button.setEnabled(has);self.calibrate_button.setEnabled(self.active)

    def start_analysis(self):
        if not self.initial.text().strip():self.show_message("請填入起始場內人數，確定無人時請輸入 0。",True);self.initial.setFocus();return
        if not self.operator.text().strip():self.show_message("請填入操作人員。",True);self.operator.setFocus();return
        if not self.capture or len(self.view.points)!=2:return
        a,b=self.view.points
        self.starting=True;self.view.editing=False;self.update_buttons();self.show_message("正在載入 YOLO11m 與雙追蹤器，第一次可能需要數十秒，請稍候…")
        self.enqueue("start",dict(source="camera",initial=self.initial.text().strip(),capacity=self.capacity.value(),operator=self.operator.text().strip(),closing=self.closing_time.time().toString("HH:mm"),direction="up" if self.direction.currentIndex()==0 else "down",quality="standard" if self.quality.currentIndex()==0 else "fast",gate=dict(x1=a[0],y1=a[1],x2=b[0],y2=b[1],frame_width=self.view.width_px,frame_height=self.view.height_px)))

    def request_frame(self):
        if not self.active or self.pending or self.frame_pending or not self.capture:return
        snap=self.capture.snapshot()
        if not snap:return
        frame,sequence,stamp=snap
        if sequence==self.last_sequence:return
        elapsed=stamp if self.capture.kind=="file" else max(0.0,stamp-self.start_mono)
        if self.capture.kind!="file" and stamp<self.start_mono:return
        self.last_sequence=sequence;self.frame_pending=True;self.enqueue("frame",dict(pixels=frame.tobytes(),shape=frame.shape,elapsed=elapsed))

    def stop_analysis(self):
        self.active=False;self.starting=False;self.close_capture();self.view.editing=False;self.update_buttons();self.show_message("正在停止並儲存紀錄…");self.enqueue("stop")

    def source_ended(self):
        if self.active:self.stop_analysis()

    def capture_error(self,text):
        self.close_capture()
        if self.active or self.starting:self.active=False;self.starting=False;self.enqueue("stop")
        self.update_buttons();self.show_message(text,True)

    @Slot(str, object)
    def on_result(self,operation,result):
        self.pending=max(0,self.pending-1)
        if operation=="shutdown":
            self.shutdown_done=True;self.worker_thread.quit();self.worker_thread.wait(3000);self.close();return
        if self.closing:
            if operation=='stop':
                self.render_state(result)
                if self.recording_capture:self.recording_capture.recorder.discard_buffer()
            return
        if operation=='cameras':self.apply_cameras(result)
        elif operation=="start":
            self.starting=False
            if not self.capture:self.enqueue("stop");return
            self.active=True;self.capture.analysing=True;self.start_mono=time.monotonic();self.last_sequence=-1;self.previous_frame_wall=None
            self.recording_capture=self.capture;self.recording_session=result["session"]["id"]
            self.view.reset_tracking();self.view.point_mode=True;self.view.banner="辨識中 · ByteTrack ＋ BoT-SORT";self.render_state(result);self.show_message("辨識已開始。主畫面顯示人員點位與軌跡，右下角為原始影像。")
        elif operation=="frame":
            import numpy as np
            frame=np.frombuffer(result.pop("pixels"),np.uint8).reshape(result.pop("shape"))
            if self.recording_capture and self.recording_session==result['state']['session']['id']:
                stamp=result['state']['session']['elapsed']
                if self.recording_capture.kind!='file':stamp+=self.start_mono
                self.recording_capture.recorder.record_tracks(result['boxes'],stamp)
            if result.get("gap_reset"):self.view.reset_tracking()
            self.frame_pending=False;self.view.set_image(qimage(frame),result["boxes"],result["state"]["session"]["elapsed"])
            wall=time.monotonic();fps=0 if self.previous_frame_wall is None else 1/(wall-self.previous_frame_wall);self.previous_frame_wall=wall
            self.view.banner=f"辨識中 · {fps:.1f} FPS · {result['processing_ms']:.0f} ms · 雙追蹤器"
            self.render_state(result["state"])
            if self.capture and self.capture.kind=="file" and self.active:self.capture.next_event.set()
            # Process the newest available frame as soon as the worker is free.
            # The timer is a watchdog, rather than an extra pause per inference.
            if self.active:QTimer.singleShot(0,self.request_frame)
        elif operation=="history":self.show_history(result)
        elif operation=="export":self.export_result(result)
        elif operation=="evidence":
            if self.reviewing_contact is not None:self.show_contact_evidence(result)
            else:self.show_evidence(result)
        else:
            self.render_state(result)
            if operation=="stop":
                if self.recording_capture:self.recording_capture.recorder.discard_buffer()
                self.view.banner="辨識已停止 · 保留最後畫面"
                self.show_message(self.last_failure or "已停止，事件與操作紀錄已儲存在本機。",bool(self.last_failure))
            elif operation=="calibrate":self.view.reset_tracking();self.show_message("已依現場清點建立新基準，過去待確認事件已封存。")
            elif operation=="review":self.show_message("人工確認已保存。")
            elif operation=="review_contact":self.show_message("觸線查核已保存；進出人數維持原本跨線核對結果。")
            elif operation=="emergency":self.show_emergency(result)
            elif operation=="load_history":
                self.view.reset_tracking();self.view.image=None;self.view.points=[];self.view.point_mode=False;self.view.editing=False;self.gate_label.setText("歷史工作階段 · 請在下方人工查核區查看保存短片")
                self.view.banner="歷史紀錄 · 非即時畫面";self.show_message("已載入歷史紀錄。開始新辨識前，請重新清點起始人數。")
        self.update_buttons();self.view.update()

    @Slot(str,str)
    def on_error(self,operation,text):
        self.pending=max(0,self.pending-1)
        if operation=='cameras':self.camera_scanning=False;self.camera_refresh.setEnabled(True)
        if operation=="shutdown":self.shutdown_done=True;self.worker_thread.quit();self.worker_thread.wait(3000);self.close();return
        if operation=="frame":self.last_failure=text;self.frame_pending=False;self.active=False;self.close_capture();self.enqueue("stop")
        if operation=="start":self.starting=False;self.view.editing=True
        self.update_buttons();self.show_message(f"{text}",True)

    def render_state(self,state):
        if not isinstance(state,dict) or not state.get("session"):return
        self.state=state;s=state["session"];n=state["summary"]
        interval=33
        if self.tick.interval()!=interval:self.tick.setInterval(interval)
        self.view.set_state(state)
        contacts=s.get("contacts",[]);pending=sum(item["status"]=="pending" for item in contacts)
        if self.recording_capture and self.recording_session==s["id"]:
            requests=[('contacts',item,item) for item in contacts]
            requests += [('events',event,dict(event.get('target',{}),id=event['id'],x=event.get('target',{}).get('x',0),y=event.get('target',{}).get('y',0))) for event in state.get('event_clip_requests',[])]
            for category,contact,target in requests:
                key=(s["id"],category,contact["id"])
                if key not in self.clip_requested and contact.get("clip_status")=="waiting":
                    self.clip_requested.add(key)
                    stamp=contact["time_sec"] if self.recording_capture.kind=="file" else self.start_mono+contact["time_sec"]
                    relative=f"{s['id']}/{category}/{int(contact['id']):06d}.mp4"
                    self.recording_capture.recorder.request(target,stamp,self.data_dir/s["id"]/category,relative,s["gate"])
        if self.contact_session!=s["id"]:self.contact_session=s["id"];self.contact_count=len(contacts);self.contact_signature=None
        elif len(contacts)>self.contact_count:
            self.contact_count=len(contacts);self.tabs.setCurrentIndex(self.contacts_tab)
        self.contact_button.setText(f"！藍點碰到門線：{pending} 筆待查核　↓ 前往下方人工查核" if pending else f"↓ 人工查核：{len(contacts)} 筆提醒，皆已查核" if contacts else "↓ 人工查核：尚無藍點觸線提醒")
        self.contact_button.setStyleSheet("background:#123c5b;color:#bce7ff;border:2px solid #77c8ff;font-weight:600" if pending else "")
        self.tabs.setTabText(self.contacts_tab,f"人工查核（{pending}）" if pending else "人工查核")
        signature=(s["id"],json.dumps(contacts,sort_keys=True))
        if signature!=self.contact_signature:
            self.contact_signature=signature;self.contact_table.setRowCount(min(200,len(contacts)))
            for row,contact in enumerate(contacts[-200:][::-1]):
                at=(datetime.fromisoformat(s["started_at"])+timedelta(seconds=contact["time_sec"])).strftime("%H:%M:%S")
                clip_status=contact.get("clip_status","waiting")
                video_text={"waiting":"準備中","collecting":"收集觸線後 5 秒…","ready":"前 5 秒＋後 5 秒","partial":f"前 {contact.get('before_seconds',0):.1f}／後 {contact.get('after_seconds',0):.1f} 秒（不足）","error":"短片無法建立"}.get(clip_status,"準備中")
                values=[at,f"{contact['method']} #{contact['track_id']}","待人工查核" if contact["status"]=="pending" else "已查核",video_text,contact.get("outcome","—")]
                for col,value in enumerate(values):self.contact_table.setItem(row,col,QTableWidgetItem(value))
                button=QPushButton("開啟短片與查核" if contact["status"]=="pending" else "查看短片與紀錄");button.clicked.connect(lambda checked=False,c=contact:self.review_contact(c));self.contact_table.setCellWidget(row,5,button)
        if self.active and not self.starting and s["status"]!="active":self.active=False;self.close_capture()
        self.device_label.setText(f"本機運算 · {s['device']}");self.occupancy.setText(str(n["occupancy"]))
        self.range_label.setText(f"可能 {n['lower']}–{n['upper']} 人" if n["lower"]!=n["upper"] else "目前無已觀測的未確認差異")
        self.limit_label.setText(f"人數上限 {s['capacity']}　依上界剩 {max(0,s['capacity']-n['upper'])} 人")
        self.meter.setValue(max(0,min(100,round(n["upper"]/s["capacity"]*100))))
        self.count_note.setText("起始人數或事件需核對：出現負值。" if n["inconsistent"] else "歷史／最後紀錄，不能代表目前狀況。" if s["status"]!="active" else "範圍不涵蓋雙追蹤器共同漏檢。")
        for key,label in self.mini.items():label.setText("—" if n[key] is None else f"{n[key]}%" if key=="agreement" else str(n[key]))
        events=state["events"];signature=(s["id"],json.dumps(events,sort_keys=True))
        if signature!=self.event_signature:
            self.event_signature=signature;self.events.clearContents();self.events.setRowCount(min(100,len(events)))
            for row,event in enumerate(events[:100]):
                at=(datetime.fromisoformat(s["started_at"])+timedelta(seconds=event["time_sec"])).strftime("%H:%M:%S")
                clip_text={'waiting':'準備中','collecting':'收集中','ready':'可播放','partial':'部分影片','error':'無法建立','unavailable':'未錄製','not_requested':'—'}.get(event.get('clip_status'),'未錄製')
                values=[at+(" 進入" if event["direction"]=="IN" else " 離開")," / ".join(("BT" if x["method"]=="ByteTrack" else "BS")+f" #{x['track_id']}" for x in event["sources"]),STATUS[event["status"]],clip_text]
                for col,value in enumerate(values):
                    item=QTableWidgetItem(value);item.setToolTip(event.get('clip_note','') if col==3 else event.get('reason',''));self.events.setItem(row,col,item)
                if event["status"] in ("pending","accepted","ignored"):
                    button=QPushButton("影片核對" if clip_text in ('可播放','部分影片') else '查看');button.clicked.connect(lambda checked=False,e=event:self.review_event(e));self.events.setCellWidget(row,4,button)
        alerts=s["alerts"]
        self.warning.setVisible(bool(alerts) and s["status"]=="active")
        if alerts:self.warning.setText(alerts[-1]["message"]+("（影格尚未更新）" if not state["fresh"] else ""))
        self.notices.setText("\n".join(readable_time(a["at"])+"　"+a["message"] for a in alerts[-5:]) or "尚無通知。通知與收工警示保存在本機；Telegram 尚未串接。")
        self.summary.setText(f"開始：{readable_time(s['started_at'])}　起始：{s['initial']} 人　進入：{n['in_count']}　離開：{n['out_count']}　校正差額：{n['offset']:+d}")
        self.hourly.setText("　".join(f"{hour}時：進{v['IN']}／出{v['OUT']}" for hour,v in state.get("hourly",{}).items()) or "尚無已確認事件")
        metrics=state["metrics"];raw=state["raw_counts"]
        self.system_info.setText(f"最後影格：{readable_time(s['last_frame_at'])}　已處理 {s['frames']} 幀　取樣中斷 {len(s['gaps'])} 次\nByteTrack：進{raw['ByteTrack']['in_count']}／出{raw['ByteTrack']['out_count']}　BoT-SORT：進{raw['BoT-SORT']['in_count']}／出{raw['BoT-SORT']['out_count']}　偵測 {metrics.get('detection_ms',0):.1f} ms")
        outside=metrics.get('outside_gate_rejections',{})
        if any(outside.values()):self.system_info.setText(self.system_info.text()+f"\n近期門線段外換側未計入：BT {outside.get('ByteTrack',0)}／BS {outside.get('BoT-SORT',0)} 次，請確認門線涵蓋出入口。")
        audit=state["audit"]
        self.audit_info.setText("\n".join(f"{readable_time(a['at'])}　{a['operator']}：{a['reason']}" for a in audit[:2]) or "尚無人工操作紀錄")

    def review_event(self,event):
        self.reviewing_contact=None
        self.reviewing=event
        if event.get("evidence"):self.enqueue("evidence",dict(path=event["evidence"]))
        else:self.show_evidence({})

    def review_contact(self,contact):
        self.reviewing_contact=contact
        if contact.get("evidence"):self.enqueue("evidence",dict(path=contact["evidence"]))
        else:self.show_contact_evidence({})

    def show_contact_evidence(self,result):
        self.show_review_evidence(self.reviewing_contact,result,'contacts')

    def show_review_evidence(self,contact,result,category):
        is_event=category=='events';target=contact.get('target') or (contact['sources'][0] if is_event and contact.get('sources') else contact)
        dialog=QDialog(self);dialog.setWindowTitle("跨線事件影片與人次核對" if is_event else "藍點觸線短片與人工查核");dialog.resize(720,820);layout=QVBoxLayout(dialog)
        availability=QLabel();availability.setWordWrap(True);availability.hide();layout.addWidget(availability)
        media=QTabWidget();video_panel=QWidget();video_layout=QVBoxLayout(video_panel);clip_status=QLabel("正在收集觸線後 5 秒影像，完成後可直接在此播放。");clip_status.setWordWrap(True);video_layout.addWidget(clip_status)
        media.addTab(video_panel,"過線前後 5 秒短片");snapshot=QWidget();snapshot_layout=QVBoxLayout(snapshot)
        if result.get("image"):
            image=QPixmap();image.loadFromData(base64.b64decode(result["image"].split(",")[-1]));label=QLabel();label.setPixmap(image.scaled(640,350,Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation));label.setAlignment(Qt.AlignmentFlag.AlignCenter);snapshot_layout.addWidget(label)
        else:snapshot_layout.addWidget(QLabel("這筆提醒未取得當下截圖。"))
        media.addTab(snapshot,"觸線當下截圖");layout.addWidget(media,1)
        decision_buttons=[];loaded=False
        folder=self.data_dir/self.state["session"]["id"]/category;video_path=folder/f"{int(contact['id']):06d}.mp4";metadata_path=video_path.with_suffix(".clip.json")
        watcher=QTimer(dialog);watcher.setInterval(500);dialog.finished.connect(watcher.stop)
        def load_clip():
            nonlocal loaded
            if loaded:return
            info=contact
            if metadata_path.is_file():
                try:info=json.loads(metadata_path.read_text(encoding="utf-8"))
                except (ValueError,OSError):return
            status=info.get("clip_status","unavailable" if is_event else "waiting")
            for button in decision_buttons:button.setEnabled(True)
            if status in ("ready","partial") and video_path.is_file():
                try:player=ReviewPlayer(video_path,info.get("before_seconds",0),dialog)
                except ValueError as error:
                    clip_status.setText(str(error));availability.setText(str(error));availability.show();loaded=True;watcher.stop()
                    if result.get('image'):media.setCurrentIndex(1)
                    return
                video_layout.addWidget(player,1);dialog.finished.connect(player.release)
                text=f"已保留觸線前 {info.get('before_seconds',0):.1f} 秒、後 {info.get('after_seconds',0):.1f} 秒。"
                if status=="partial":text+=" 時長不足："+info.get("clip_note","")
                if info.get("max_frame_gap",0)>1:text+=" 影像有中斷，請搭配現場確認。"
                text+=' 黃色框標示本筆待查核人員。'
                clip_status.setText(text);loaded=True;watcher.stop()
                if not info.get('target_highlight'):
                    clip_status.setText(text+' 正在定位舊短片人員…')
                    worker=ReviewTargetWorker(video_path,info.get('before_seconds',0),target,self);self.review_workers.append(worker)
                    worker.ready.connect(player.apply_targets);player.annotation_ready.connect(lambda note:clip_status.setText(text.split(' 黃色框')[0]+' '+note));dialog.finished.connect(worker.stop)
                    worker.finished.connect(lambda:self.review_workers.remove(worker) if worker in self.review_workers else None)
                    worker.start()
            elif status in ('ready','partial','error','unavailable','not_requested'):
                message=info.get('clip_note') or ('短片檔案不存在，請搭配當下截圖查核。' if status in ('ready','partial') else '舊版未錄製這筆過線影片，僅有保存截圖，無法補回。')
                clip_status.setText(message);availability.setText(message);availability.show()
                loaded=True;watcher.stop()
                if result.get('image'):media.setCurrentIndex(1)
            elif status=='waiting':clip_status.setText('正在準備本筆過線影片，完成後可直接播放。')
        watcher.timeout.connect(load_clip);watcher.start();QTimer.singleShot(0,load_clip)
        label=QLabel((contact.get('reason','')+'\n這筆過線人次是否成立？有＝算入，沒有＝忽略。') if is_event else f"{contact['method']} #{contact['track_id']} 單一追蹤器碰到門線。\n儲存查核不會變更人數；需要調整時，請核對跨線事件或使用人數校正。");label.setWordWrap(True);layout.addWidget(label)
        if (not is_event and contact['status']!='pending') or (is_event and contact['status'] in ('agreed','superseded')):
            label=QLabel(f"結論：{contact.get('outcome','—')}　查核人：{contact.get('operator','—')}\n{contact.get('reason','')}\n{readable_time(contact.get('reviewed_at'))}");label.setWordWrap(True);layout.addWidget(label)
            buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);buttons.rejected.connect(dialog.reject);layout.addWidget(buttons);dialog.exec();return
        layout.addWidget(QLabel('黃色框的人有通過門線嗎？直接選有或沒有即可儲存。'))
        buttons=QHBoxLayout()
        def save(outcome):
            operator=self.operator.text().strip() or self.state['session']['operator']
            if is_event:self.enqueue('review',dict(id=contact['id'],decision='accepted' if outcome=='有通過' else 'ignored',operator=operator))
            else:self.enqueue("review_contact",dict(id=contact["id"],outcome=outcome,operator=operator))
            dialog.accept()
        for text,outcome in [('有','有通過'),('沒有','未通過')]:
            button=QPushButton(text);button.setMinimumHeight(38);button.setEnabled(False);button.clicked.connect(lambda checked=False,value=outcome:save(value));decision_buttons.append(button);buttons.addWidget(button)
        close=QPushButton('稍後再審');close.clicked.connect(dialog.reject);buttons.addWidget(close);layout.addLayout(buttons);dialog.exec()

    def show_evidence(self,result):
        self.show_review_evidence(self.reviewing,result,'events')

    def calibrate(self):
        if not self.active:return
        target,ok=QInputDialog.getInt(self,"人工校正","請輸入現場清點後的實際場內人數：",max(0,self.state["summary"]["occupancy"]),0,100000)
        if not ok:return
        reason,ok=QInputDialog.getText(self,"校正原因","填入原因，過去待確認事件會封存：")
        if ok and reason.strip():self.enqueue("calibrate",dict(target=target,operator=self.operator.text(),reason=reason))

    def show_emergency(self,state):
        snapshot=state["session"]["emergencies"][-1];n=snapshot["summary"]
        QMessageBox.information(self,"緊急清點已留存",f"場內估算：{n['occupancy']} 人\n可能範圍：{n['lower']}–{n['upper']} 人\n最後影格：{readable_time(snapshot['last_frame_at'])}\n\n請同步安排現場確認，這不是實名點名名冊。")

    def show_history(self,rows):
        if self.active:self.show_message("請先停止辨識，再開啟歷史紀錄。",True);return
        if not rows:QMessageBox.information(self,"歷史紀錄","目前沒有已儲存的工作階段。");return
        dialog=QDialog(self);dialog.setWindowTitle("開啟歷史工作階段");dialog.resize(650,350);layout=QVBoxLayout(dialog);listing=QListWidget()
        for row in rows:listing.addItem(f"{readable_time(row['started_at'])}　{row['operator']}　進{row['summary']['in_count']}／出{row['summary']['out_count']}")
        listing.setCurrentRow(0);layout.addWidget(listing);buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Open|QDialogButtonBox.StandardButton.Cancel);layout.addWidget(buttons);buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject)
        if dialog.exec()==QDialog.DialogCode.Accepted and listing.currentRow()>=0:self.close_capture();self.enqueue("load_history",dict(id=rows[listing.currentRow()]["id"]))

    def export_result(self,result):
        kind=self.export_format;path,_=QFileDialog.getSaveFileName(self,"匯出紀錄",str(APP_DIR/f"人流紀錄.{kind}"),"CSV (*.csv)" if kind=="csv" else "JSON (*.json)")
        if path:Path(path).write_text(result[kind],encoding="utf-8");self.show_message("已匯出："+path)

    def open_records(self):
        self.data_dir.mkdir(parents=True,exist_ok=True);QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.data_dir)))

    def closeEvent(self,event):
        if self.shutdown_done:
            for worker in self.review_workers:worker.stop()
            for capture in self.retired:
                capture.stop()
            if any(capture.isRunning() or capture.recorder.is_encoding() for capture in self.retired) or any(worker.isRunning() for worker in self.review_workers):
                event.ignore();QTimer.singleShot(200,self.close);return
            event.accept();return
        event.ignore()
        if self.closing:return
        self.closing=True;self.active=False;self.tick.stop();self.poll.stop();self.close_capture();self.setEnabled(False);self.show_message("正在保存紀錄並關閉程式…");self.enqueue('stop');self.enqueue("shutdown")


def self_test(data_dir,report_path,require_gpu=False):
    """Frozen-package verification with real frames, never opens a camera."""
    import cv2
    application=Inference(data_dir)
    source=RESOURCE_DIR/"test_media/input.mp4"
    cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES,round(fps*6))
    ok,frame=cap.read();assert ok,"Bundled video cannot be decoded"
    height,width=frame.shape[:2]
    config=dict(source="camera",initial=10,capacity=35,operator="封裝驗證",closing="23:59",direction="up",quality="fast",gate=dict(x1=251,y1=29,x2=582,y2=146,frame_width=width,frame_height=height))
    available_cameras=application.request('cameras',{})
    assert all(item['name'] and item['id'] for item in available_cameras)
    state=application.request("start",config)
    if require_gpu:assert state['session']['device_type']=='cuda',state['session']['device']
    count=0;max_boxes=0;started=time.perf_counter();detection_times=[];processing_times=[]
    for i in range(115):
        if i:
            ok,frame=cap.read()
            assert ok
        result=application.request("frame",dict(pixels=frame.tobytes(),shape=frame.shape,elapsed=i/fps))
        image=qimage(frame);assert not image.isNull()
        assert set(result["boxes"])==set(METHODS)
        max_boxes=max(max_boxes,sum(len(v) for v in result["boxes"].values()))
        detection_times.append(result['detection_ms']);processing_times.append(result['processing_ms'])
        count+=1
    inference_seconds=time.perf_counter()-started
    compute_info=application.request('compute_info',{})
    assert compute_info['model_device'].startswith('cuda' if state['session']['device_type']=='cuda' else 'cpu'),compute_info
    cap.release();state=application.request("stop",{})
    assert state["session"]["frames"]==count
    assert max_boxes>0,"Validation must include real tracked people"
    export=application.request("export",{});assert json.loads(export["json"])["session"]["status"]=="stopped"
    rows=application.request("history",{});assert any(x["id"]==state["session"]["id"] for x in rows)
    application.request("shutdown",{})
    from point_scene import LineContactMonitor,person_points
    single={"ByteTrack":[dict(id=1,box=[300,100,340,180])],"BoT-SORT":[]}
    both={**single,"BoT-SORT":[dict(id=9,box=[300,100,340,180])]}
    test_gate=dict(x1=100,y1=180,x2=540,y2=180,frame_width=640,frame_height=360)
    assert not LineContactMonitor().update(both,0,test_gate)
    assert LineContactMonitor().update(single,0,test_gate)
    assert len(person_points(both))==1 and person_points(both)[0]["paired"]
    clip_folder=data_dir/"clip-check";recorder=ReviewRecorder();cap=cv2.VideoCapture(str(source));requested=False
    try:
        for index in range(round(fps*11.2)+1):
            ok,frame=cap.read();assert ok
            stamp=index/fps;recorder.add(frame,stamp)
            recorder.record_tracks({'ByteTrack':[dict(id=1,box=[280,70,340,180])],'BoT-SORT':[]},stamp)
            if not requested and stamp>=6:
                recorder.request(dict(id="1",x=320,y=180,method='ByteTrack',track_id=1,box=[280,70,340,180]),6,clip_folder,"clip-check/000001.mp4",test_gate);requested=True
    finally:cap.release();recorder.close()
    clip=json.loads((clip_folder/"000001.clip.json").read_text(encoding="utf-8"));assert clip["clip_status"]=="ready",clip
    assert clip.get('target_highlight') and clip.get('target_samples'),clip
    player=ReviewPlayer(clip_folder/"000001.mp4",clip["before_seconds"]);player.slider.setValue(30);player.seek();assert player.slider.value()==30;player.release()
    report=dict(ok=True,frozen=FROZEN,frames=count,seconds=round(time.perf_counter()-started,2),device=state["session"]["device"],isolated_inference_process=True,max_visible_track_boxes=max_boxes,events=len(state["events"]),qt_image_conversion=True,model_loaded=True,dual_tracker=True,persistence=True,export=True,history=True,green_blue_dots=True,single_tracker_contact_alert=True,review_clip_5s_each=True,clip_before_after=[clip["before_seconds"],clip["after_seconds"]],native_review_player=True,named_camera_discovery=True,camera_names=[item['name'] for item in available_cameras],physical_camera_opened=False)
    report['device_type']=state['session']['device_type'];report['cpu_only_test']=os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'
    report['yellow_target_review_clip']=True
    report.update(compute_info);report.update(inference_seconds=round(inference_seconds,2),mean_detection_ms=round(sum(detection_times)/count,2),mean_processing_ms=round(sum(processing_times)/count,2))
    Path(report_path).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return 0


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--data-dir",type=Path);parser.add_argument("--self-test",type=Path);checks=parser.add_mutually_exclusive_group();checks.add_argument('--self-test-cpu',action='store_true');checks.add_argument('--self-test-require-gpu',action='store_true')
    args=parser.parse_args();data_dir=(args.data_dir or APP_DIR/"紀錄").resolve();data_dir.mkdir(parents=True,exist_ok=True)
    if args.self_test_cpu:
        if not args.self_test:parser.error('--self-test-cpu requires --self-test')
        os.environ['CUDA_VISIBLE_DEVICES']='-1'
    if getattr(sys,"stdout",None) is None:
        logs=APP_DIR/"logs";logs.mkdir(exist_ok=True);stream=(logs/"執行紀錄.log").open("a",encoding="utf-8",buffering=1);sys.stdout=sys.stderr=stream
    faulthandler.enable(file=sys.stderr,all_threads=True)
    application=QApplication(sys.argv);application.setApplicationName("工地人流");application.setOrganizationName("FlowGate");application.setStyle("Fusion");application.setStyleSheet(STYLE)
    if args.self_test:return self_test(data_dir,args.self_test,args.self_test_require_gpu)
    window=MainWindow(data_dir);window.show()
    return application.exec()


if __name__=="__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    try:sys.exit(main())
    except Exception:
        traceback.print_exc()
        if QApplication.instance() and '--self-test' not in sys.argv:QMessageBox.critical(None,"工地人流啟動失敗","程式啟動失敗。請確認整個資料夾已完整解壓縮，並查看 logs 中的執行紀錄。")
        sys.exit(1)
