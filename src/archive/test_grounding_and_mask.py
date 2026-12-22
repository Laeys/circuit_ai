import os
import re
import json
import time
import cv2
import numpy as np
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

img_path = os.path.expanduser("~/circuit_ai/images/IMG_2808.jpeg")
out_dir = os.path.expanduser("~/circuit_ai/outputs/opencv_debug")
os.makedirs(out_dir, exist_ok=True)

# 1. OpenCV 自動裁切乾淨的純電路圖 ROI（加大左右留白，保留 1 mA 與 Vout 標籤）
img = cv2.imread(img_path)
h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

k_h_roi = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 1))
k_v_roi = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 18))
long_wires = cv2.bitwise_or(
    cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_h_roi),
    cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_v_roi)
)
num_l, _, stats_l, _ = cv2.connectedComponentsWithStats(long_wires, connectivity=8)
boxes = [(s[0], s[1], s[0]+s[2], s[1]+s[3]) for s in stats_l[1:] if s[2] >= 25 or s[3] >= 25]

rx1 = max(0, min(b[0] for b in boxes) - 45)
ry1 = max(0, min(b[1] for b in boxes) - 22)
rx2 = min(w, max(b[2] for b in boxes) + 45)
ry2 = min(h, max(b[3] for b in boxes) + 22)

roi_img = img[ry1:ry2, rx1:rx2].copy()
roi_bin = binary[ry1:ry2, rx1:rx2]
rh, rw = roi_img.shape[:2]
roi_path = os.path.join(out_dir, "IMG_2808_roi.png")
cv2.imwrite(roi_path, roi_img)
print(f"1. 已裁切純電路圖: {roi_path} (尺寸 {rw} x {rh})")

# 2. 載入本地 Qwen3-VL-8B 執行 2D 元件座標定位 (Grounding)
model_id = "Qwen/Qwen3-VL-8B-Instruct"
print("2. 載入 Qwen3-VL-8B-Instruct 執行元件座標框選...")
t0 = time.time()
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="auto"
)
print(f"   模型載入完成，耗時: {time.time() - t0:.2f} 秒")

prompt = """Locate every electronic component symbol in this schematic diagram:
- All MOSFET transistors (there are 7 transistors: 4 PMOS on top row, 3 NMOS on bottom row)
- The circular current source (1 mA)
- The capacitor (100 fF)

Draw tight bounding boxes around ONLY the graphic symbol body of each component (exclude text labels like M1, 1 mA, 100 fF and exclude long external wires).
Output strictly a JSON list using normalized 0-1000 coordinates [x1, y1, x2, y2]:
[
  {"label": "PMOS_bias", "bbox_2d": [x1, y1, x2, y2]}
]"""

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": roi_path},
        {"type": "text", "text": prompt},
    ],
}]

t1 = time.time()
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt"
).to(model.device)
gen_ids = model.generate(**inputs, max_new_tokens=1000)
trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)]
out_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
print(f"   座標偵測完成，推論耗時: {time.time() - t1:.2f} 秒\n")
print("========== Qwen3-VL 元件座標原始輸出 ==========")
print(out_text)

# 3. 解析 JSON 並將 0~1000 相對座標換算回 ROI 像素座標
match = re.search(r"\[.*\]", out_text, re.DOTALL)
if not match:
    raise ValueError("無法從模型輸出解析 JSON 陣列，請把上方輸出貼給老師檢查。")
detections = json.loads(match.group(0))

# 提取 ROI 內的導線
k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1))
k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11))
roi_wires = cv2.bitwise_or(
    cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, k_h),
    cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, k_v)
)

panel_boxes = roi_img.copy()
masked_wires = roi_wires.copy()
pixel_boxes = []

print("\n========== 換算後的元件像素框 ==========")
for det in detections:
    lbl = det.get("label", "comp")
    bbox = det.get("bbox_2d") or det.get("box_2d")
    if not bbox or len(bbox) != 4:
        continue
    x1 = max(0, min(rw, int(round(bbox[0] / 1000.0 * rw))))
    y1 = max(0, min(rh, int(round(bbox[1] / 1000.0 * rh))))
    x2 = max(0, min(rw, int(round(bbox[2] / 1000.0 * rw))))
    y2 = max(0, min(rh, int(round(bbox[3] / 1000.0 * rh))))
    if x1 > x2: x1, x2 = x2, x1
    if y1 > y2: y1, y2 = y2, y1
    pixel_boxes.append((lbl, x1, y1, x2, y2))
    print(f"  {lbl:14s}: ({x1:3d}, {y1:3d}) -> ({x2:3d}, {y2:3d})  [寬={x2-x1}, 高={y2-y1}]")

    # Panel 1: 畫綠色元件框
    cv2.rectangle(panel_boxes, (x1, y1), (x2, y2), (0, 180, 0), 1)
    cv2.putText(panel_boxes, lbl, (x1, max(10, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 140, 0), 1, cv2.LINE_AA)

    # 挖空元件內部導線（避免從元件本體短路）
    masked_wires[y1:y2, x1:x2] = 0

# 4. 挖空元件後，重新執行 OpenCV 連通節點分組
num_n, labels, stats_n, centroids_n = cv2.connectedComponentsWithStats(masked_wires, connectivity=8)
nets = []
for i in range(1, num_n):
    x, y, bw, bh, area = stats_n[i]
    if area >= 12:
        nets.append((i, x, y, bw, bh, area, centroids_n[i]))
nets.sort(key=lambda item: item[5], reverse=True)

palette = [
    (0, 0, 230), (220, 100, 0), (0, 165, 0), (180, 0, 180),
    (0, 140, 220), (180, 140, 0), (230, 0, 110), (80, 80, 220),
    (0, 180, 150), (120, 60, 200), (60, 160, 80), (200, 80, 80)
]

panel_nets = cv2.addWeighted(roi_img, 0.22, np.full_like(roi_img, 255), 0.78, 0)
# 畫出淡淡的灰框標示「被挖空的元件位置」
for lbl, x1, y1, x2, y2 in pixel_boxes:
    cv2.rectangle(panel_nets, (x1, y1), (x2, y2), (190, 190, 190), 1)

print(f"\n========== 挖空元件後的獨立節點結果 ==========")
print(f"偵測到獨立連通節點數: {len(nets)}")
for idx, (lbl_id, x, y, bw, bh, area, (cx, cy)) in enumerate(nets, 1):
    color = palette[(idx - 1) % len(palette)]
    panel_nets[labels == lbl_id] = color
    cv2.putText(panel_nets, f"N{idx}", (int(cx) - 6, int(cy) - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
    print(f"  N{idx:02d}: 範圍 X=[{x:3d}~{x+bw:3d}], Y=[{y:3d}~{y+bh:3d}] | 面積={area} px")

sep = np.full((rh, 8, 3), 200, dtype=np.uint8)
combined = np.hstack([panel_boxes, sep, panel_nets])
out_vis = os.path.join(out_dir, "IMG_2808_masked_nets.png")
cv2.imwrite(out_vis, combined)
print(f"\n視覺化檢查圖已存至: {out_vis}")
