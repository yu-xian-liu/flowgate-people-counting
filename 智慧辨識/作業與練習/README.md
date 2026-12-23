# 智慧辨識課程｜作業與練習

這裡整理課程的作業程式和 Colab 練習。期末專題的介面、執行方式與數據圖表在[專題首頁](../期末專題/README.md)。

## 作業程式

| 日期 | 主題 | 程式 |
| --- | --- | --- |
| 10/19 | Fashion-MNIST 服飾分類，依作業 PDF 重建，學習率 0.005、訓練 15 個 epoch | [Colab 筆記本（重建版）](assignments/1019-fashion-mnist/rebuilt_assignment.ipynb) |
| 11/02 | 工地安全檢查 Construction-PPE，頭部安全帽分類與電子圍籬 | [Colab 筆記本](assignments/1102-construction-ppe/assignment.ipynb) · [Python 程式](assignments/1102-construction-ppe/construction_ppe_colab.py) |

開啟 11/02 筆記本後，可在 Colab 選擇 T4 GPU，並在程式提示時提供原課程使用的 `construction-ppe.zip`。程式會處理標註、訓練三層 CNN 與 ResNet18、執行獨立測試並產生警報示範。

10/19 的重建版依 PDF 截圖的十類服飾標籤選用 Fashion-MNIST。筆記本使用 CNN 和 Adam，並產生訓練曲線、測試準確率、分類報告與混淆矩陣。重建版在 RTX 4050 實跑 15 個 epoch，測試集答對 9,117 / 10,000 張，準確率為 91.17%。

## 練習程式碼

| 主題 | 筆記本 |
| --- | --- |
| CNN 基礎 | [Colab CNN 教學操作手冊](practice/cnn/colab-cnn-basics.ipynb) |
| 工地安全檢查 | [CNN 實作操作手冊](practice/cnn/construction-safety-cnn.ipynb) · [Hard Hat Detection 資料集延伸實作](practice/cnn/hard-hat-detection-extension.ipynb) |
| YOLO11m 追蹤 | [BoT-SORT](practice/yolo-tracking/01-bot-sort.ipynb) · [ByteTrack](practice/yolo-tracking/02-byte-track.ipynb) · [DeepSORT](practice/yolo-tracking/03-deep-sort.ipynb) |

透過 GitHub 可查看程式碼。要執行時，可下載 `.ipynb` 再用 Colab 開啟。各筆記本內有資料與執行步驟。YOLO 追蹤練習可使用自備影片或攝影機。筆記本已清除舊執行輸出，儲存格的程式與文字內容維持原樣。
