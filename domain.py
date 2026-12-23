"""Counting and review rules. No GPU or web dependencies."""
from __future__ import annotations
import copy
import math
from datetime import datetime
from zoneinfo import ZoneInfo

METHODS = ("ByteTrack", "BoT-SORT")


def now_iso():
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")


def integer(value, name, minimum=0, maximum=100000):
    if isinstance(value, bool):
        raise ValueError(f"{name}必須是整數")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name}必須是整數") from None
    if str(number) != str(value).strip() or not minimum <= number <= maximum:
        raise ValueError(f"{name}必須介於 {minimum} 與 {maximum}")
    return number


class Ledger:
    """One-to-one geometric event agreement; never equate IDs across trackers.

    A short settlement window lets competing candidates arrive before matching.
    Ambiguous many-to-many candidates stay separate and require review. Ranges
    cover optional events, including potential duplicates; they are not a
    statistical confidence interval and cannot bound shared detector failures.
    """
    def __init__(self, initial, width, height):
        self.initial = integer(initial, "起始人數")
        self.radius = max(16.0, math.hypot(width, height) * 0.025)
        self.window = 0.8
        self.settle = 1.6
        self.raw = []
        self.events = []
        self.audit = []
        self.offset = 0
        self.serial = 0

    def feed(self, method, event, received_at):
        if method not in METHODS:
            raise ValueError("不支援的追蹤器")
        # Retransmitting the same crossing must not create another person.
        if any(r['method']==method and r['track_id']==event['track_id'] and r['direction']==event['direction'] and abs(r['time_sec']-event['time_sec'])<1e-6 for r in self.raw):return
        row = copy.deepcopy(event)
        row.update(method=method, received_at=float(received_at), consumed=False,
                   key=f"{method}:{len(self.raw)+1}")
        self.raw.append(row)

    def advance(self, elapsed, flush=False):
        self._reconcile_late(elapsed,flush)
        pool = [r for r in self.raw if not r["consumed"]]
        edges = {r["key"]: [] for r in pool}
        for i, a in enumerate(pool):
            for b in pool[i+1:]:
                if a["method"] == b["method"] or a["direction"] != b["direction"]:
                    continue
                if abs(a["time_sec"]-b["time_sec"]) <= self.window and math.hypot(a["x"]-b["x"], a["y"]-b["y"]) <= self.radius:
                    edges[a["key"]].append(b)
                    edges[b["key"]].append(a)
        for row in pool:
            if row["consumed"]:
                continue
            candidates = edges[row["key"]]
            mature = flush or elapsed-row["received_at"] >= self.settle
            if not mature:
                continue
            if len(candidates) == 1 and len(edges[candidates[0]["key"]]) == 1:
                other = candidates[0]
                if not (flush or elapsed-other["received_at"] >= self.settle):
                    continue
                self._emit([row, other], "agreed", "兩追蹤器在時間、方向與位置上唯一配對")
            else:
                # Do not break an ambiguous graph by consuming its first member.
                component = {row["key"]: row}
                queue = [row]
                while queue:
                    for nxt in edges[queue.pop()["key"]]:
                        if nxt["key"] not in component:
                            component[nxt["key"]] = nxt
                            queue.append(nxt)
                if not all(flush or elapsed-x["received_at"] >= self.settle for x in component.values()):
                    continue
                for member in component.values():
                    self._emit([member], "pending", "多筆事件配對不唯一，請核對是否為同一人次" if len(component)>1 else "只有一個追蹤器記錄到，請核對畫面")

    def _compatible(self,a,b):
        return a['method']!=b['method'] and a['direction']==b['direction'] and abs(a['time_sec']-b['time_sec'])<=self.window and math.hypot(a['x']-b['x'],a['y']-b['y'])<=self.radius

    def _reconcile_late(self,elapsed,flush):
        """Attach a uniquely matched late counterpart without counting twice."""
        fresh=[r for r in self.raw if not r['consumed']]
        if not fresh:return
        by_key={r['key']:r for r in self.raw};owners={}
        for event in self.events:
            if len(event['sources'])==1 and event['status'] in ('pending','accepted','ignored'):
                key=event['sources'][0]['key']
                if key in by_key and any(self._compatible(by_key[key],row) for row in fresh):owners[key]=event
        pool=fresh+[by_key[key] for key in owners]
        edges={r['key']:[b for b in pool if self._compatible(r,b)] for r in pool}
        for row in fresh:
            if row['consumed'] or not (flush or elapsed-row['received_at']>=self.settle):continue
            candidates=edges[row['key']]
            if len(candidates)!=1:continue
            other=candidates[0];event=owners.get(other['key'])
            if event is None or len(event['sources'])!=1 or len(edges[other['key']])!=1:continue
            event['sources'].append({k:row[k] for k in ('method','track_id','time_sec','x','y','key')})
            row['consumed']=True;event['late_counterpart']=True
            if event['status']=='pending':event.update(status='agreed',reason='第二追蹤器較晚確認，已唯一配對為同一人次')
            self.audit.append(dict(type='reconciliation',at=now_iso(),operator='系統',reason='較晚到達的第二追蹤器事件併入原人次；保留人工核對決定。',event_id=event['id']))

    def _emit(self, rows, status, reason):
        if any(r["consumed"] for r in rows):
            return
        if status=='agreed':
            for old in reversed(self.events):
                if old['status'] not in ('agreed','accepted') or old['direction']!=rows[0]['direction']:continue
                if not 0<=min(r['time_sec'] for r in rows)-old['time_sec']<=3:continue
                shared=[r for r in rows if any(s['method']==r['method'] and s['track_id']==r['track_id'] for s in old['sources'])]
                reversed_between=any(e['direction']!=old['direction'] and old['time_sec']<e['time_sec']<min(r['time_sec'] for r in rows) and any(s['method']==r['method'] and s['track_id']==r['track_id'] for s in e['sources'] for r in shared) for e in self.events)
                if shared and not reversed_between:
                    status='pending';reason='相同追蹤 ID 短時間再次同向過線，疑似重複人次，請人工核對';break
        self.serial += 1
        self.events.append(dict(id=str(self.serial), direction=rows[0]["direction"],
            time_sec=min(r["time_sec"] for r in rows), status=status, reason=reason,
            sources=[{k: r[k] for k in ("method", "track_id", "time_sec", "x", "y", "key")} for r in rows],
            evidence=rows[0].get("evidence"), created_at=now_iso(),
            target={k:rows[0][k] for k in ('method','track_id','x','y','box') if k in rows[0]},
            clip_status='waiting' if status=='pending' else 'not_requested'))
        for row in rows:
            row["consumed"] = True

    def review(self, event_id, decision, operator, reason):
        if decision not in ("accepted", "ignored"):
            raise ValueError("確認動作不正確")
        event = next((e for e in self.events if e["id"] == str(event_id)), None)
        if not event:
            raise ValueError("找不到這筆事件")
        boundary = max((a.get("boundary", 0) for a in self.audit if a["type"] == "calibration"), default=0)
        if int(event["id"]) <= boundary:
            raise ValueError("這筆事件已由人工清點校正封存，請核對校正紀錄")
        if event["status"] == "agreed":
            raise ValueError("一致事件請使用人數校正處理")
        previous = event["status"]
        event["status"] = decision
        self.audit.append(dict(type="review", at=now_iso(), operator=operator, reason=reason,
                               event_id=event_id, previous=previous, decision=decision))

    def calibrate(self, target, operator, reason):
        target = integer(target, "校正人數")
        before = self.summary()["occupancy"]
        # A checkpoint settles every past uncertain event as excluded, then
        # rebases all historical counts at the supplied actual headcount.
        # This prevents a later review of an old event from undoing the fix.
        for event in self.events:
            if event["status"] == "pending":
                event["status"] = "superseded"
        unconsumed = [r for r in self.raw if not r["consumed"]]
        for row in unconsumed:
            self._emit([row], "superseded", "已由人工清點校正覆蓋")
        self.offset += target-before
        self.audit.append(dict(type="calibration", at=now_iso(), operator=operator,
            reason=reason, before=before, target=target, delta=target-before,
            boundary=self.serial))

    def summary(self):
        included = [e for e in self.events if e["status"] in ("agreed", "accepted")]
        pending = [e for e in self.events if e["status"] == "pending"]
        waiting = [r for r in self.raw if not r["consumed"]]
        n_in = sum(e["direction"] == "IN" for e in included)
        n_out = sum(e["direction"] == "OUT" for e in included)
        center = self.initial+self.offset+n_in-n_out
        uncertain = pending+waiting
        lower = center-sum(e["direction"] == "OUT" for e in uncertain)
        upper = center+sum(e["direction"] == "IN" for e in uncertain)
        agreed = sum(e["status"] == "agreed" for e in self.events)
        denominator = agreed+len([e for e in self.events if e["status"] != "agreed"])
        return dict(occupancy=center, lower=lower, upper=upper, in_count=n_in,
            out_count=n_out, pending=len(pending), settling=len(waiting),
            agreement=round(100*agreed/denominator, 1) if denominator else None,
            agreed=agreed, total=len(self.events), offset=self.offset,
            inconsistent=lower < 0)

    def to_dict(self):
        return copy.deepcopy(self.__dict__)

    @classmethod
    def from_dict(cls, data):
        item = cls(0, 640, 360)
        item.__dict__.update(copy.deepcopy(data))
        return item
