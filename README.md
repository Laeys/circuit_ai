# Circuit AI 電路圖拓樸辨識與 SPICE 匯出模組

## 執行環境
- 主機：`192.168.20.39`
- Python 虛擬環境：`source ~/marker_test/marker_env/bin/activate`
- 核心套件：OpenCV 4.11.0, NumPy 2.5.5, PyTorch, Transformers

## 目錄與檔案說明
- `images/`：輸入之原始電路圖（範例：`IMG_2808.jpeg`, `CG_amp.png`）
- `src/test_opencv_topology.py`：Step 1 - 偵測元件與導線，輸出 `outputs/IMG_2808_opencv_ir.json` 與視覺化檢查圖
- `src/validate_ir.py`：Step 2 - 物理規則防呆審查（極性/短路/懸空），輸出 `outputs/IMG_2808_verified_ir.json`
- `src/export_spice.py`：Step 3 - 合併 VLM 數值與 OpenCV 拓樸，輸出標準 `outputs/IMG_2808_verified.sp`
- `src/test_generalization_cg.py`：泛化測試版（支援灰底與鋸齒電阻）
- `src/archive/`：開發階段之舊版測試腳本（網站整合無須使用）

## 獨立測試指令順序
1. `python3 src/test_opencv_topology.py`
2. `python3 src/validate_ir.py`
3. `python3 src/export_spice.py`
