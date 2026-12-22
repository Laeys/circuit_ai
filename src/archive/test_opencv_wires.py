import os
import cv2
import numpy as np

img_path = os.path.expanduser("~/circuit_ai/images/IMG_2808.jpeg")
out_dir = os.path.expanduser("~/circuit_ai/outputs/opencv_debug")
os.makedirs(out_dir, exist_ok=True)

# 1. 讀取圖片並轉灰階、自動二值化 (白線黑底)
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f"找不到圖片: {img_path}")

h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
otsu_thresh, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# 2. 針對 462x512 解析度，用 13px 長條濾出水平線與垂直線（自動過濾英文文字）
LINE_LEN = 13
kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_LEN, 1))
kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, LINE_LEN))

horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_h)
vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_v)
wires = cv2.bitwise_or(horiz, vert)

# 3. 統計初步連通的導線區塊 (候選電氣節點)
num_nets, labels, stats, centroids = cv2.connectedComponentsWithStats(wires, connectivity=8)
valid_nets = []
for i in range(1, num_nets):
    area = stats[i, cv2.CC_STAT_AREA]
    if area >= 15:  # 過濾極小雜訊
        x, y, bw, bh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        valid_nets.append((i, x, y, bw, bh, area))

# 計算電路區大概的 Y 軸範圍
if valid_nets:
    roi_y1 = min(n[2] for n in valid_nets)
    roi_y2 = max(n[2] + n[4] for n in valid_nets)
else:
    roi_y1, roi_y2 = 0, h

# 4. 偵測實心黑圓點 (Solder Dots)：先用 4x4 橢圓擦掉細線，再檢查是否與導線相連
kernel_dot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
dots_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_dot)
wires_dilated = cv2.dilate(wires, np.ones((5, 5), np.uint8), iterations=1)

num_dots, _, d_stats, d_centroids = cv2.connectedComponentsWithStats(dots_mask, connectivity=8)
junctions = []
for i in range(1, num_dots):
    dx, dy, dw, dh, d_area = d_stats[i]
    aspect = dw / max(dh, 1)
    # 面積介於 8~120、形狀接近圓形/方形，且必須碰觸到導線
    if 8 <= d_area <= 120 and 0.5 <= aspect <= 2.0:
        if np.any(wires_dilated[dy:dy+dh, dx:dx+dw] > 0):
            cx, cy = int(round(d_centroids[i][0])), int(round(d_centroids[i][1]))
            junctions.append((cx, cy, d_area))

# 依由左到右、由上到下排序接點
junctions.sort(key=lambda p: (p[0], p[1]))

# 5. 繪製三合一除錯圖 (原圖 | 純導線 | 彩色疊圖)
panel1 = img.copy()
panel2 = cv2.cvtColor(wires, cv2.COLOR_GRAY2BGR)
panel3 = cv2.addWeighted(img, 0.35, np.full_like(img, 255), 0.65, 0)

# 水平線畫藍色、垂直線畫綠色
panel3[horiz > 0] = (230, 120, 0)
panel3[vert > 0] = (0, 170, 0)

# 實心接點畫紅圈並標記編號 D1, D2...
for idx, (cx, cy, area) in enumerate(junctions, 1):
    cv2.circle(panel3, (cx, cy), 6, (0, 0, 255), 2)
    cv2.putText(panel3, f"D{idx}", (cx + 6, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 220), 1, cv2.LINE_AA)

sep = np.full((h, 6, 3), 200, dtype=np.uint8)
combined = np.hstack([panel1, sep, panel2, sep, panel3])

debug_path = os.path.join(out_dir, "IMG_2808_opencv_debug.png")
cv2.imwrite(debug_path, combined)

print("========== OpenCV 導線與接點初步分析 ==========")
print(f"圖片大小: {w} x {h} | Otsu 自動門檻值: {otsu_thresh:.1f}")
print(f"自動偵測電路區垂直範圍 (Y 軸): {roi_y1} ~ {roi_y2} px")
print(f"初步偵測連通導線區塊數 (候選節點): {len(valid_nets)}")
print(f"偵測到實心接點 (Solder Dots) 數: {len(junctions)}")
for idx, (cx, cy, area) in enumerate(junctions, 1):
    print(f"  D{idx}: 座標=({cx}, {cy}), 面積={area} px")
print(f"\n視覺化三合一檢查圖已存至: {debug_path}")
