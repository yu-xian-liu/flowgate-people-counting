# FlowGate 工地人流

智慧辨識課程期末專題。這套 Windows 桌面應用程式使用攝影機或影片監看單一出入口，記錄人員進出、估計場內人數，並讓操作人員核對有疑義的過線事件。

[查看智慧辨識課程的作業程式與 Colab 練習](coursework/README.md)

## 系統功能

- YOLO11m 偵測人員，ByteTrack 與 BoT-SORT 共用同一組偵測結果。
- 開啟預覽後自訂門線、進入方向和起始人數。綠點代表兩個追蹤器皆辨識到，藍點代表只有一個追蹤器辨識到。
- 兩個追蹤器能唯一配對時納入計數。待確認過線事件保留前後各 5 秒的查核短片，並以黃色框標示對象。按「有」或「沒有」完成查核。
- 支援 USB／內建攝影機、RTSP 與本機影片。在可用的 NVIDIA GPU 中優先選用 RTX 4050，並支援 CPU 執行。

## 成果圖表

![場內人數變化與待確認範圍](charts/03_場內人數變化與待確認範圍.png)

一場約 17 分半鐘的桌面版分析共記錄 168 筆過線事件，其中 155 筆獲得兩個追蹤器一致判定，13 筆待確認。程式將進入 63 人次、離開 92 人次納入計數。以起始 92 人估算，分析結束時為 63 人。

[查看十張數據圖表與資料說明](charts/README.md)

## 從原始碼執行

在 Windows 64 位元準備 Python 3.12，於專案資料夾開啟 PowerShell。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-install.txt
New-Item -ItemType Directory -Path weights -Force
Invoke-WebRequest -Uri 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt' -OutFile 'weights/yolo11m.pt'
.\.venv\Scripts\python.exe desktop.py
```

已有專案原本的 `weights/yolo11m.pt` 時，可以直接把它複製到相同位置。模型來源為 [Ultralytics YOLO11 模型文件](https://docs.ultralytics.com/models/yolo11/) 與 [官方權重發布頁](https://github.com/ultralytics/assets/releases/tag/v8.3.0)。

依序選擇影像來源、開啟預覽、在畫面點選門線兩端，輸入起始人數及操作人員，再按「確認門線並開始」。

## 封裝桌面版

```powershell
.\.venv\Scripts\python.exe build_exe.py
```

封裝成果位於 `重新封裝/dist/工地人流`。使用時保留該資料夾內的 `_internal`，雙擊 `工地人流.exe`。如要使用程式內建的封裝自檢，請在封裝前放入原驗證影片 `test_media/input.mp4`。

## 程式入口

| 檔案 | 內容 |
| --- | --- |
| `desktop.py` | 桌面介面、影像擷取、人工查核 |
| `core.py` | YOLO11m 辨識與工作階段 |
| `tracking_legacy.py` | 追蹤器與門線判斷 |
| `domain.py` | 事件配對、計數與人工判定 |
| `review_clips.py` | 保存影片與標記待查核對象 |
