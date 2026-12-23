"""Bounded camera buffer and event-only local review clips."""
from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import bisect,json,threading
import cv2
import numpy as np
from review_target import target_samples,box_at,draw_target

ENCODER=ThreadPoolExecutor(max_workers=1,thread_name_prefix='review-clip')


def write_metadata(path,data):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


class ReviewRecorder:
    def __init__(self,fps=15,buffer_seconds=15):
        self.fps=fps;self.buffer_seconds=buffer_seconds;self.frames=deque();self.jobs={};self.requested=set()
        self.lock=threading.Lock();self.last_stamp=None;self.closed=False
        self.futures=[]
        self.tracks=deque()

    def submit(self,job,reason):
        with self.lock:job['target_boxes']=target_samples(list(self.tracks),job['contact'])
        future=ENCODER.submit(self.encode,job,reason)
        with self.lock:self.futures.append(future)

    def record_tracks(self,boxes,stamp):
        with self.lock:
            self.tracks.append((stamp,{m:[dict(row,box=list(row['box'])) for row in rows] for m,rows in boxes.items()}))
            while self.tracks and stamp-self.tracks[0][0]>self.buffer_seconds:self.tracks.popleft()

    def add(self,frame,stamp):
        with self.lock:
            if self.closed or (self.last_stamp is not None and stamp-self.last_stamp<1/self.fps-1e-5):return
            self.last_stamp=stamp
        ok,blob=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,80])
        if not ok:return
        record=(stamp,blob.tobytes())
        ready=[]
        with self.lock:
            if self.closed:return
            self.frames.append(record)
            while self.frames and stamp-self.frames[0][0]>self.buffer_seconds:self.frames.popleft()
            for key,job in list(self.jobs.items()):
                if stamp<=job['end']+1/self.fps:job['frames'].append(record)
                if stamp>=job['end']:
                    ready.append(self.jobs.pop(key))
        for job in ready:self.submit(job,'window_complete')

    def request(self,contact,stamp,folder,relative_path,gate):
        path=Path(folder)/f"{int(contact['id']):06d}.mp4";metadata=path.with_suffix('.clip.json')
        key=str(path)
        with self.lock:
            if key in self.requested:return
            self.requested.add(key)
            job=dict(path=path,metadata=metadata,relative_path=relative_path,event_stamp=stamp,start=stamp-5,end=stamp+5,gate=dict(gate),contact=dict(contact),fps=self.fps,
                frames=[record for record in self.frames if stamp-5<=record[0]<=stamp+5+1/self.fps])
            path.parent.mkdir(parents=True,exist_ok=True)
            write_metadata(metadata,dict(clip_status='collecting',clip=relative_path,requested_before=5,requested_after=5))
            complete=bool(self.frames and self.frames[-1][0]>=stamp+5)
            if not complete and not self.closed:self.jobs[key]=job
        if complete or self.closed:self.submit(job,'window_complete' if complete else 'capture_stopped')

    @staticmethod
    def encode(job,reason):
        writer=None
        try:
            frames=job['frames']
            if not frames:raise ValueError('觸線附近沒有可用影像')
            stamps=[record[0] for record in frames];start=max(job['start'],stamps[0]);end=min(job['end'],stamps[-1])
            if end-start<.05:raise ValueError('可用影像不足以產生短片')
            first=cv2.imdecode(np.frombuffer(frames[0][1],np.uint8),cv2.IMREAD_COLOR)
            if first is None:raise ValueError('無法解碼緩衝影像')
            height,width=first.shape[:2];out_size=(width-width%2,height-height%2)
            writer=cv2.VideoWriter(str(job['path']),cv2.VideoWriter_fourcc(*'mp4v'),job['fps'],out_size)
            if not writer.isOpened():raise ValueError('無法建立 MP4 短片')
            gate=job['gate'];previous_index=None;decoded=None
            targets=job.get('target_boxes',[])
            if not targets and job['contact'].get('box'):targets=[[job['event_stamp'],job['contact']['box']]]
            frame_count=max(2,round((end-start)*job['fps'])+1)
            for index in range(frame_count):
                stamp=min(end,start+index/job['fps']);source_index=max(0,bisect.bisect_right(stamps,stamp)-1)
                if source_index!=previous_index:
                    decoded=cv2.imdecode(np.frombuffer(frames[source_index][1],np.uint8),cv2.IMREAD_COLOR);previous_index=source_index
                    if decoded is None:raise ValueError('短片影像解碼失敗')
                frame=decoded.copy()
                cv2.line(frame,(round(gate['x1']),round(gate['y1'])),(round(gate['x2']),round(gate['y2'])),(255,240,220),2)
                offset=stamp-job['event_stamp']
                cv2.rectangle(frame,(0,0),(min(width,410),30),(18,28,38),-1)
                cv2.putText(frame,f"LINE CONTACT {offset:+.1f}s",(10,21),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,220,170),1,cv2.LINE_AA)
                if abs(offset)<=.2:
                    cv2.circle(frame,(round(job['contact']['x']),round(job['contact']['y'])),max(7,round(height*.025)),(255,200,119),2)
                draw_target(frame,box_at(targets,stamp))
                if frame.shape[1::-1]!=out_size:frame=cv2.resize(frame,out_size)
                writer.write(frame)
            writer.release();writer=None
            check=cv2.VideoCapture(str(job['path']));ok,_=check.read();check.release()
            if not ok:raise ValueError('短片驗證失敗')
            before=max(0,job['event_stamp']-start);after=max(0,end-job['event_stamp'])
            complete=before>=4.85 and after>=4.85
            gaps=[b-a for a,b in zip(stamps,stamps[1:])]
            note='' if complete else '啟動時緩衝不足或影像提前結束，僅保留實際取得的畫面。'
            write_metadata(job['metadata'],dict(clip_status='ready' if complete else 'partial',clip=job['relative_path'],requested_before=5,requested_after=5,
                before_seconds=round(before,2),after_seconds=round(after,2),duration_seconds=round(frame_count/job['fps'],2),fps=job['fps'],max_frame_gap=round(max(gaps,default=0),3),clip_note=note,finish_reason=reason,target_highlight=bool(targets),target_samples=[[t-start,box] for t,box in targets if start-.2<=t<=end+.2]))
        except Exception as exc:
            write_metadata(job['metadata'],dict(clip_status='error',clip=job['relative_path'],clip_note=str(exc)[:400]))
        finally:
            if writer is not None:writer.release()

    def close(self):
        with self.lock:
            if self.closed:return
            self.closed=True;jobs=list(self.jobs.values());self.jobs.clear()
        for job in jobs:self.submit(job,'capture_stopped')
        for future in self.futures[:]:future.result()

    def discard_buffer(self):
        with self.lock:self.frames.clear();self.tracks.clear()

    def is_encoding(self):
        with self.lock:return any(not future.done() for future in self.futures)
