import os
import cv2
import numpy as np

roi_path = os.path.expanduser("~/circuit_ai/outputs/opencv_debug/IMG_2808_roi.png")
out_dir = os.path.expanduser("~/circuit_ai/outputs/opencv_debug")

roi_img = cv2.imread(roi_path)
if roi_img is None:
    raise FileNotFoundError(f"找不到純電路圖: {roi_path}")

rh, rw = roi_img.shape[:2]
gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
_, roi_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# 1. 恢復 13px 門檻，徹底濾除文字標籤雜訊，萃取純淨水平／垂直導線
LINE_LEN = 13
k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_LEN, 1))
k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, LINE_LEN))
horiz = cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, k_h)
vert = cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, k_v)
roi_wires = cv2.bitwise_or(horiz, vert)

# ==========================================================
# 2. 純 OpenCV 幾何偵測：抓出 MOSFET、電容、電流源的精確像素框
# ==========================================================
components = []

# (A) 偵測 MOSFET：尋找垂直線中「成對緊鄰的平行雙豎線 (Gate + Channel)」
num_v, _, stats_v, _ = cv2.connectedComponentsWithStats(vert, connectivity=8)
v_bars = []
for i in range(1, num_v):
    x, y, bw, bh, area = stats_v[i]
    if 13 <= bh <= 34 and bw <= 6:
        v_bars.append((i, x, y, x + bw, y + bh, bw, bh))

cand_pairs = []
for a in range(len(v_bars)):
    for b in range(a + 1, len(v_bars)):
        _, x1a, y1a, x2a, y2a, _, bha = v_bars[a]
        _, x1b, y1b, x2b, y2b, _, bhb = v_bars[b]
        # 確保 a 在左、b 在右
        if x1a > x1b:
            x1a, y1a, x2a, y2a, bha, x1b, y1b, x2b, y2b, bhb = (
                x1b, y1b, x2b, y2b, bhb, x1a, y1a, x2a, y2a, bha
            )
        h_gap = x1b - x2a
        v_overlap = min(y2a, y2b) - max(y1a, y1b)
        min_h = min(bha, bhb)
        max_h = max(bha, bhb)
        if 1 <= h_gap <= 7 and (v_overlap / min_h) >= 0.65 and (min_h / max_h) >= 0.55:
            cand_pairs.append((h_gap, a, b, min(x1a, x1b), min(y1a, y1b), max(x2a, x2b), max(y2a, y2b)))

cand_pairs.sort(key=lambda t: t[0])
used_bars = set()
mosfets = []
for h_gap, a, b, x1, y1, x2, y2 in cand_pairs:
    if a in used_bars or b in used_bars:
        continue
    used_bars.add(a)
    used_bars.add(b)
    mosfets.append((x1, y1, x2, y2))

# 依「先上排再下排、由左到右」排序
mosfets.sort(key=lambda box: (box[1] // 40, box[0]))
for idx, (x1, y1, x2, y2) in enumerate(mosfets, 1):
    components.append({"label": f"MOS_{idx}", "type": "MOSFET", "box": (x1, y1, x2, y2)})

# (B) 偵測電容：尋找水平線中「等寬且上下緊鄰的雙橫線」，且上下皆接有導線
k_h_cap = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 1))
horiz_cap = cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, k_h_cap)
num_h, _, stats_h, _ = cv2.connectedComponentsWithStats(horiz_cap, connectivity=8)
h_bars = []
for i in range(1, num_h):
    x, y, bw, bh, area = stats_h[i]
    if 10 <= bw <= 24 and bh <= 5:
        h_bars.append((i, x, y, x + bw, y + bh, bw, bh))

used_h = set()
cap_idx = 0
for a in range(len(h_bars)):
    for b in range(a + 1, len(h_bars)):
        if a in used_h or b in used_h:
            continue
        _, x1a, y1a, x2a, y2a, bwa, _ = h_bars[a]
        _, x1b, y1b, x2b, y2b, bwb, _ = h_bars[b]
        if y1a > y1b:
            x1a, y1a, x2a, y2a, bwa, x1b, y1b, x2b, y2b, bwb = (
                x1b, y1b, x2b, y2b, bwb, x1a, y1a, x2a, y2a, bwa
            )
        v_gap = y1b - y2a
        h_overlap = min(x2a, x2b) - max(x1a, x1b)
        min_w, max_w = min(bwa, bwb), max(bwa, bwb)
        if 2 <= v_gap <= 8 and (h_overlap / min_w) >= 0.75 and (min_w / max_w) >= 0.80:
            cx = (min(x1a, x1b) + max(x2a, x2b)) // 2
            # 確認極板上方與下方都有引腳導線（藉此排除接地符號）
            has_top = np.any(roi_bin[max(0, y1a - 7):max(0, y1a - 1), max(0, cx - 2):min(rw, cx + 3)] > 0)
            has_bot = np.any(roi_bin[min(rh, y2b + 2):min(rh, y2b + 8), max(0, cx - 2):min(rw, cx + 3)] > 0)
            if has_top and has_bot:
                used_h.add(a)
                used_h.add(b)
                cap_idx += 1
                components.append({
                    "label": f"CAP_{cap_idx}", "type": "Capacitor",
                    "box": (min(x1a, x1b), y1a, max(x2a, x2b), y2b)
                })

# (C) 偵測電流源：使用霍夫圓偵測半徑 7~16px 的圓形符號
blur = cv2.GaussianBlur(gray, (3, 3), 0)
circles = cv2.HoughCircles(
    blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20,
    param1=100, param2=18, minRadius=7, maxRadius=16
)
if circles is not None:
    src_idx = 0
    for c in np.round(circles[0, :]).astype(int):
        cx, cy, r = int(c[0]), int(c[1]), int(c[2])
        # 確認不與 MOSFET 重疊，且圓形上下有接導線
        overlap_mos = any((x1 - 4 <= cx <= x2 + 4 and y1 - 4 <= cy <= y2 + 4) for x1, y1, x2, y2 in mosfets)
        has_top = np.any(roi_bin[max(0, cy - r - 6):max(0, cy - r), max(0, cx - 3):min(rw, cx + 4)] > 0)
        has_bot = np.any(roi_bin[min(rh, cy + r):min(rh, cy + r + 6), max(0, cx - 3):min(rw, cx + 4)] > 0)
        if not overlap_mos and (has_top or has_bot):
            src_idx += 1
            components.append({
                "label": f"ISRC_{src_idx}", "type": "CurrentSource",
                "box": (max(0, cx - r), max(0, cy - r), min(rw, cx + r), min(rh, cy + r))
            })

# ==========================================================
# 3. 挖空所有偵測到的元件本體，重新計算獨立電氣節點
# ==========================================================
panel_boxes = roi_img.copy()
masked_wires = roi_wires.copy()

type_colors = {"MOSFET": (0, 170, 0), "Capacitor": (210, 90, 0), "CurrentSource": (0, 110, 230)}
print("========== 純 OpenCV 幾何偵測元件清單 ==========")
print(f"總計偵測到元件數: {len(components)}")
for comp in components:
    lbl = comp["label"]
    ctype = comp["type"]
    x1, y1, x2, y2 = comp["box"]
    print(f"  {lbl:8s} ({ctype:13s}): ({x1:3d}, {y1:3d}) -> ({x2:3d}, {y2:3d}) [寬={x2-x1:2d}, 高={y2-y1:2d}]")
    cv2.rectangle(panel_boxes, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), type_colors[ctype], 1)
    cv2.putText(panel_boxes, lbl, (x1 - 2, max(10, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, type_colors[ctype], 1, cv2.LINE_AA)
    # 挖空元件本體，切斷元件內部的假導通
    pad = 2
    masked_wires[max(0, y1 - pad):min(rh, y2 + pad), max(0, x1 - pad):min(rw, x2 + pad)] = 0

num_n, labels, stats_n, centroids_n = cv2.connectedComponentsWithStats(masked_wires, connectivity=8)
nets = []
for i in range(1, num_n):
    x, y, bw, bh, area = stats_n[i]
    if area >= 15:
        nets.append((i, x, y, bw, bh, area, centroids_n[i]))
nets.sort(key=lambda item: item[5], reverse=True)

palette = [
    (0, 0, 230), (220, 90, 0), (0, 165, 0), (180, 0, 180),
    (0, 140, 220), (180, 130, 0), (230, 0, 110), (70, 70, 220),
    (0, 175, 140), (120, 60, 200), (60, 150, 70), (200, 80, 80)
]

panel_nets = cv2.addWeighted(roi_img, 0.22, np.full_like(roi_img, 255), 0.78, 0)
for comp in components:
    x1, y1, x2, y2 = comp["box"]
    cv2.rectangle(panel_nets, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (180, 180, 180), 1)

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
out_vis = os.path.join(out_dir, "IMG_2808_opencv_symbols_nets.png")
cv2.imwrite(out_vis, combined)
print(f"\n視覺化檢查圖已存至: {out_vis}")
