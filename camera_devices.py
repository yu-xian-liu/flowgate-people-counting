"""Named DirectShow devices and local selection preferences.

Enumeration does not open a camera. Resolve the remembered device again just
before opening, since OpenCV capture indices may change after USB hot-plugging.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import hashlib,json
import cv2


def camera_catalog(enumerator=None):
    if enumerator is None:
        from cv2_enumerate_cameras import enumerate_cameras
        enumerator=enumerate_cameras
    raw=list(enumerator(cv2.CAP_DSHOW))
    names=Counter((item.name or '未提供名稱的攝影機').strip() for item in raw)
    cameras=[]
    for item in raw:
        name=(item.name or '未提供名稱的攝影機').strip()
        path=(item.path or '').strip().casefold()
        if path:
            token=hashlib.sha256(path.encode('utf-8')).hexdigest()
            identity='dshow:path:'+token;rememberable=True
        elif names[name]==1:
            token=hashlib.sha256(name.casefold().encode('utf-8')).hexdigest()
            identity='dshow:name:'+token;rememberable=True
        else:
            # Identical devices without a device path cannot be remembered safely.
            token=hashlib.sha256(f'{name}:{item.index}'.encode('utf-8')).hexdigest()
            identity='unidentified:'+token;rememberable=False
        label=name if names[name]==1 else f'{name}（識別 {token[:6].upper()}）'
        cameras.append(dict(id=identity,name=name,label=label,index=int(item.index),backend=int(item.backend),rememberable=rememberable))
    return cameras


def resolve_camera(selection,catalog=None):
    devices=camera_catalog() if catalog is None else catalog
    matches=[item for item in devices if item['id']==selection.get('id')]
    if len(matches)!=1:
        raise ValueError(f"找不到「{selection.get('name','所選攝影機')}」，可能已拔除或裝置識別已改變。請按「重新偵測」並確認預覽。")
    return matches[0]


def selected_device_id(devices,current_id,remembered):
    identifiers={item['id'] for item in devices}
    if current_id in identifiers:return current_id
    preferred=remembered.get('id')
    if preferred:return preferred if preferred in identifiers else None
    if remembered.get('requires_confirmation'):return None
    return devices[0]['id'] if devices else None


class CameraPreferences:
    def __init__(self,path):self.path=Path(path);self.value=self.load()
    def load(self):
        try:
            saved=json.loads(self.path.read_text(encoding='utf-8-sig'))
            if not isinstance(saved,dict):return {}
            return {key:saved[key] for key in ('id','name','requires_confirmation') if key in saved and isinstance(saved[key],(str,bool))}
        except (OSError,ValueError):return {}
    def remember(self,device):
        saved=dict(name=device['name'])
        if device.get('rememberable'):saved['id']=device['id']
        else:saved['requires_confirmation']=True
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temporary=self.path.with_suffix('.tmp');temporary.write_text(json.dumps(saved,ensure_ascii=False,indent=2),encoding='utf-8');temporary.replace(self.path)
        self.value=saved
