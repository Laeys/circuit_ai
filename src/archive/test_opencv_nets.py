import os
import cv2
import numpy as np

img_path = os.path.expanduser("~/circuit_ai/images/IMG_2808.jpeg")
out_dir = os.path.expanduser("~/circuit_ai/outputs/opencv_debug")
os.makedirs(out_dir, exist_ok=True)

img = cv2.imread(img_path)
h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# 1. 先用較長的線段濾波 (18px) 鎖定「純電路圖區域」，自動排除上下英文文字
k_h_roi = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 1))
k_v_roi = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 18))
long_wires = cv2.bitwise_or(
    cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_h_roi),
    cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_v_roi)
)

num_l, _, stats_l, _ = cv2.connectedComponentsWithStats(long_wires, connectivity=8)
boxes = []
for i in range(1, num_l):
    x, y, bw, bh, area = stats_l[i]
    # 只保留跨度至少 25px 的主幹導線（文字雜訊不會有這麼長的直線）
    if bw >= 25 or bh >= 25:
        boxes.append((x, y, x + bw, y + bh))

pad = 25
rx1 = max(0, min(b[0] for b in boxes) - pad)
ry1 = max(0, min(b[1] for b in boxes) - pad)
rx2 = min(w, max(b[2] for b in boxes) + pad)
ry2 = min(h, max(b[3] for b in boxes) + pad)

# 2. 裁切出純電路圖 ROI，再提取 13px 導線
roi_img = img[ry1:ry2, rx1:rx2].copy()
roi_bin = binary[ry1:ry2, rx1:rx2]

k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1))
k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 13))
roi_wires = cv2.bitwise_or(
    cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, k_h),
    cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, k_v)
)

# 3. 針對連通導線分組並各自塗上不同顏色（候選電氣節點 N1, N2...）
num_n, labels, stats_n, centroids_n = cv2.connectedComponentsWithStats(roi_wires, connectivity=8)
nets = []
for i in range(1, num_n):
    x, y, bw, bh, area = stats_n[i]
    if area >= 20:
        nets.append((i, x, y, bw, bh, area, centroids_n[i]))

# 依面積由大到小排序，主電源軌與偏壓匯流排會排在前面
nets.sort(key=lambda item: item[5], reverse=True)

palette = [
    (0, 0, 230), (220, 100, 0), (0, 165, 0), (180, 0, 180),
    (0, 140, 220), (150, 120, 0), (230, 0, 110), (80, 80, 220),
    (0, 180, 150), (120, 60, 200)
]

canvas = cv2.addWeighted(roi_img, 0.25, np.full_like(roi_img, 255), 0.75, 0)
print("========== 純電路區 (ROI) 節點分組結果 ==========")
print(f"自動鎖定純電路範圍: X=[{rx1}..{rx2}], Y=[{ry1}..{ry2}] (尺寸 {rx2-rx1} x {ry2-ry1})")
print(f"過濾文字後剩餘連通節點數: {len(nets)}\n")

for idx, (lbl, x, y, bw, bh, area, (cx, cy)) in enumerate(nets, 1):
    color = palette[(idx - 1) % len(palette)]
    canvas[labels == lbl] = color
    cv2.putText(canvas, f"N{idx}", (int(cx) - 8, int(cy) - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    if idx <= 15:
        print(f"  N{idx:02d}: 範圍 X=[{x:3d}~{x+bw:3d}], Y=[{y:3d}~{y+bh:3d}] | 寬={bw:3d}, 高={bh:3d}, 面積={area} px")

sep = np.full((roi_img.shape[0], 8, 3), 200, dtype=np.uint8)
out_vis = np.hstack([roi_img, sep, canvas])
vis_path = os.path.join(out_dir, "IMG_2808_nets_debug.png")
cv2.imwrite(vis_path, out_vis)
print(f"\n彩色節點檢查圖已存至: {vis_path}")
