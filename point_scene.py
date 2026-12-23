"""Display-only person dots; this module never modifies counting results."""
from __future__ import annotations
import time,math


def overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right-left)*max(0, bottom-top)
    union = max(0, a[2]-a[0])*max(0, a[3]-a[1]) + max(0, b[2]-b[0])*max(0, b[3]-b[1]) - intersection
    return intersection/union if union else 0.0


def person_points(boxes):
    """Merge only a unique mutual overlap match between tracker boxes."""
    first, second = boxes.get("ByteTrack", []), boxes.get("BoT-SORT", [])
    scores = [[overlap(a["box"], b["box"]) for b in second] for a in first]

    def unique_best(values):
        ranked = sorted(enumerate(values), key=lambda item: item[1], reverse=True)
        if not ranked or ranked[0][1] < .35:return None
        if len(ranked) > 1 and ranked[0][1]-ranked[1][1] < .05:return None
        return ranked[0][0]

    used = set(); people = []
    for i, row in enumerate(first):
        j = unique_best(scores[i])
        paired = j is not None and unique_best([values[j] for values in scores]) == i
        box = row["box"]
        if paired:
            used.add(j); other = second[j]["box"]
            box = [(a+b)/2 for a, b in zip(box, other)]
        people.append(dict(key=("ByteTrack", row["id"]), x=(box[0]+box[2])/2, y=box[3], paired=paired,box=list(box)))
    for j, row in enumerate(second):
        if j not in used:
            box = row["box"]
            people.append(dict(key=("BoT-SORT", row["id"]), x=(box[0]+box[2])/2, y=box[3], paired=False,box=list(box)))
    return people


class PointScene:
    def __init__(self):
        self.trails = {}; self.people = []; self.elapsed = None
        self.origins={};self.updated_at=None;self.duration=0

    def update(self, boxes, elapsed,wall=None):
        wall=time.monotonic() if wall is None else wall
        if self.elapsed is not None and elapsed < self.elapsed:self.__init__()
        previous={p['key']:p for p in self.display_people(wall)}
        interval=.1 if self.updated_at is None else wall-self.updated_at
        self.duration=max(.04,min(.16,interval*.85));self.updated_at=wall
        self.elapsed = elapsed; self.people = person_points(boxes)
        self.origins={p['key']:(previous[p['key']]['x'],previous[p['key']]['y']) for p in self.people if p['key'] in previous and math.hypot(p['x']-previous[p['key']]['x'],p['y']-previous[p['key']]['y'])<max(80,abs(p['box'][3]-p['box'][1])*1.5)}
        for person in self.people:
            key = person["key"]
            trail = self.trails.setdefault(key, [])
            if not trail or elapsed > trail[-1][2]:trail.append((person["x"], person["y"], elapsed, person["paired"]))
        self.trails = {key: [point for point in trail[-120:] if elapsed-point[2] <= 3] for key, trail in self.trails.items()}
        self.trails = {key: trail for key, trail in self.trails.items() if trail}

    def is_animating(self,wall=None):
        wall=time.monotonic() if wall is None else wall
        return bool(self.origins and self.updated_at is not None and wall-self.updated_at<self.duration)

    def display_people(self,wall=None):
        wall=time.monotonic() if wall is None else wall
        phase=1 if self.updated_at is None or not self.duration else min(1,max(0,(wall-self.updated_at)/self.duration))
        phase=phase*phase*(3-2*phase)
        return [dict(p,x=self.origins[p['key']][0]+(p['x']-self.origins[p['key']][0])*phase,y=self.origins[p['key']][1]+(p['y']-self.origins[p['key']][1])*phase) if p['key'] in self.origins else dict(p) for p in self.people]


class LineContactMonitor:
    """Single-tracker contact reminders, separate from the counting ledger."""
    def __init__(self):self.previous={};self.latched={}

    def update(self,boxes,elapsed,gate):
        import math
        ax,ay,bx,by=(gate[name] for name in ("x1","y1","x2","y2"))
        dx,dy=bx-ax,by-ay;length=math.hypot(dx,dy)
        if not length:return []
        band=max(4,gate["frame_height"]*.018)
        def geometry(x,y):
            return ((x-ax)*dx+(y-ay)*dy)/(length*length),(dx*(y-ay)-dy*(x-ax))/length
        alerts=[]
        if self.previous and elapsed < max(p[2] for p in self.previous.values()):self.__init__()
        for person in person_points(boxes):
            key=person["key"];x,y=person["x"],person["y"];projection,distance=geometry(x,y)
            near=-band/length<=projection<=1+band/length and abs(distance)<=band
            crossed=False;previous=self.previous.get(key)
            if previous and 0<elapsed-previous[2]<=1.2:
                _,old_distance=geometry(previous[0],previous[1])
                if old_distance*distance<0:
                    fraction=old_distance/(old_distance-distance)
                    cross_x=previous[0]+fraction*(x-previous[0]);cross_y=previous[1]+fraction*(y-previous[1])
                    cross_projection,_=geometry(cross_x,cross_y)
                    crossed=0<=cross_projection<=1
                    if crossed:x,y=cross_x,cross_y
            if key in self.latched:
                if near:self.latched[key]=elapsed
                elif elapsed-self.latched[key]>1 and abs(distance)>band*2:self.latched.pop(key)
            if not person["paired"] and (near or crossed) and key not in self.latched:
                self.latched[key]=elapsed
                alerts.append(dict(method=key[0],track_id=key[1],x=round(x,3),y=round(y,3),box=person['box'],time_sec=round(elapsed,6),kind="sampled_crossing" if crossed else "line_contact"))
            self.previous[key]=(person["x"],person["y"],elapsed)
        self.previous={key:value for key,value in self.previous.items() if elapsed-value[2]<=3}
        self.latched={key:value for key,value in self.latched.items() if key in self.previous}
        return alerts
