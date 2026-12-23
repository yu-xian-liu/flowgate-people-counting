"""Target-only yellow review overlays; never used for counting or identity merging."""
from pathlib import Path
import bisect,json,math
import cv2
import numpy as np

YELLOW=(0,235,255)

def save_overlay(path,result):
    path=Path(path);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,ensure_ascii=False),encoding='utf8');temporary.replace(path)

def box_at(samples,stamp,max_gap=1.2):
    if not samples:return None
    times=[row[0] for row in samples];index=bisect.bisect_left(times,stamp)
    if index<len(samples) and abs(times[index]-stamp)<.001:return samples[index][1]
    if 0<index<len(samples) and times[index]-times[index-1]<=max_gap:
        fraction=(stamp-times[index-1])/(times[index]-times[index-1])
        return [a+(b-a)*fraction for a,b in zip(samples[index-1][1],samples[index][1])]
    closest=min(samples,key=lambda row:abs(row[0]-stamp))
    return closest[1] if abs(closest[0]-stamp)<=.20 else None

def draw_target(frame,box):
    if box is None:return frame
    height,width=frame.shape[:2];x1,y1,x2,y2=box
    a=(max(0,min(width-1,round(x1))),max(0,min(height-1,round(y1))))
    b=(max(0,min(width-1,round(x2))),max(0,min(height-1,round(y2))))
    cv2.rectangle(frame,a,b,YELLOW,max(2,round(width/360)))
    cv2.putText(frame,'CHECK',(a[0],max(16,a[1]-7)),cv2.FONT_HERSHEY_SIMPLEX,.55,YELLOW,2,cv2.LINE_AA)
    return frame

def target_samples(tracks,contact):
    return [[stamp,list(row['box'])] for stamp,boxes in tracks for row in boxes.get(contact.get('method'),[]) if row['id']==contact.get('track_id')]

def build_legacy_overlay(video,contact_at,contact,output):
    """Locate a unique historical target, then replay its track in both directions.

    The old files have no per-frame track IDs. Ambiguous anchors and lost flow
    deliberately produce no box rather than selecting a new track ID.
    """
    from core import Engine
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS) or 15
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));anchor=min(total-1,max(0,round(contact_at*fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES,anchor);ok,frame=cap.read()
    if not ok:cap.release();raise ValueError('無法讀取觸線影格')
    height,width=frame.shape[:2];box=contact.get('box');engine=None
    if box is None:
        engine=Engine();detections=engine.detect(frame);ranked=[]
        for row in detections:
            x1,y1,x2,y2=row[:4];h=max(1,y2-y1)
            score=math.hypot(((x1+x2)/2-contact['x'])*1.5,y2-contact['y'])/h
            if x1-h*.15<=contact['x']<=x2+h*.15 and y1<=contact['y']<=y2+h*.35 and score<=.65:ranked.append((score,list(map(float,row[:4]))))
        ranked.sort(key=lambda row:row[0])
        if not ranked or (len(ranked)>1 and ranked[1][0]-ranked[0][0]<.12):
            result=dict(status='ambiguous',samples=[],note='舊短片無法唯一定位待查核人員，請搭配觸線截圖確認。')
            save_overlay(output,result);cap.release();return result
        box=ranked[0][1]
    scale=min(1,640/width);grays=[];detected=[];cap.set(cv2.CAP_PROP_POS_FRAMES,0)
    while True:
        ok,image=cap.read()
        if not ok:break
        grays.append(cv2.cvtColor(cv2.resize(image,(round(width*scale),round(height*scale))),cv2.COLOR_BGR2GRAY))
        if engine is not None:detected.append(engine.detect(image))
    cap.release();samples={anchor:list(box)}
    if engine is not None:
        from tracking_legacy import make_tracker,update_tracker
        dummy=np.zeros((height,width,3),np.uint8)
        for direction in (-1,1):
            tracker=make_tracker('ByteTrack',engine.cfg,fps,'cpu')[0]
            rows=update_tracker(tracker,'ByteTrack',np.asarray([[*box,.99,0]],np.float32),dummy)
            if not rows:continue
            target_id=rows[0][0];last=anchor
            for index in range(anchor+direction,len(detected) if direction==1 else -1,direction):
                rows=update_tracker(tracker,'ByteTrack',detected[index].copy(),dummy)
                matched=next((row for row in rows if row[0]==target_id),None)
                if matched is not None:samples[index]=list(map(float,matched[1]));last=index
                if abs(index-last)/fps>1.2:break
        result=dict(status='ready',samples=[[index/fps,samples[index]] for index in sorted(samples)],note='黃色框標示本筆待查核人員；追蹤中斷時暫停標示。',source='legacy_bidirectional_bytetrack')
        save_overlay(output,result);return result
    for direction in (-1,1):
        current=np.asarray(box,dtype=np.float32)*scale;previous=grays[anchor]
        mask=np.zeros_like(previous);x1,y1,x2,y2=map(round,current)
        inset_x=round((x2-x1)*.15);inset_y=round((y2-y1)*.15)
        cv2.rectangle(mask,(max(0,x1+inset_x),max(0,y1+inset_y)),(min(mask.shape[1]-1,x2-inset_x),min(mask.shape[0]-1,y2-inset_y)),255,-1)
        points=cv2.goodFeaturesToTrack(previous,80,.02,5,mask=mask)
        if points is None or len(points)<6:continue
        for index in range(anchor+direction,len(grays) if direction==1 else -1,direction):
            image=grays[index]
            moved,status,_=cv2.calcOpticalFlowPyrLK(previous,image,points,None,winSize=(21,21),maxLevel=3)
            if moved is None:break
            back,reverse,_=cv2.calcOpticalFlowPyrLK(image,previous,moved,None,winSize=(21,21),maxLevel=3)
            if back is None:break
            good=(status.ravel()==1)&(reverse.ravel()==1)&(np.linalg.norm(back-points,axis=2).ravel()<1.5)
            if sum(good)<6 or sum(good)<len(points)*.35:break
            matrix,inliers=cv2.estimateAffinePartial2D(points[good],moved[good],method=cv2.RANSAC,ransacReprojThreshold=2)
            if matrix is None or inliers is None or sum(inliers.ravel())<6:break
            factor=math.hypot(matrix[0,0],matrix[1,0])
            if not .85<=factor<=1.15 or np.linalg.norm(matrix[:,2])>max(20,(current[3]-current[1])*.4):break
            corners=np.array([[current[0],current[1],1],[current[2],current[3],1]],np.float32)@matrix.T
            current=np.array([*corners[0],*corners[1]],np.float32)
            samples[index]=(current/scale).tolist();previous=image;points=moved[good][inliers.ravel()==1].reshape(-1,1,2)
    result=dict(status='ready',samples=[[index/fps,samples[index]] for index in sorted(samples)],note='黃色框標示本筆待查核人員；追蹤中斷時暫停標示。',source='legacy_optical_flow')
    save_overlay(output,result);return result

def overlay_process(connection,video,contact_at,contact,output):
    try:connection.send((True,build_legacy_overlay(video,contact_at,contact,output)))
    except Exception as error:connection.send((False,str(error)))
    finally:connection.close()
