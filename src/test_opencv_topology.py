import os
import json
import cv2
import numpy as np

roi_path = os.path.expanduser("~/circuit_ai/outputs/opencv_debug/IMG_2808_roi.png")
out_dir = os.path.expanduser("~/circuit_ai/outputs/opencv_debug")
ir_out_path = os.path.expanduser("~/circuit_ai/outputs/IMG_2808_opencv_ir.json")

roi_img = cv2.imread(roi_path)
if roi_img is None:
    raise FileNotFoundError(f"找不到純電路圖: {roi_path}")

rh, rw = roi_img.shape[:2]
gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
_, roi_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# 1. 萃取純淨導線（13px 濾除文字）
LINE_LEN = 13
horiz = cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (LINE_LEN, 1)))
vert = cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, LINE_LEN)))
roi_wires = cv2.bitwise_or(horiz, vert)

# 2. 偵測元件（MOSFET、電容、電流源）
components = []

# (A) MOSFET：成對平行雙豎線
num_v, _, stats_v, _ = cv2.connectedComponentsWithStats(vert, connectivity=8)
v_bars = [(i, s[0], s[1], s[0]+s[2], s[1]+s[3], s[2], s[3])
          for i, s in enumerate(stats_v[1:], 1) if 13 <= s[3] <= 34 and s[2] <= 6]

cand_pairs = []
for a in range(len(v_bars)):
    for b in range(a + 1, len(v_bars)):
        _, x1a, y1a, x2a, y2a, _, bha = v_bars[a]
        _, x1b, y1b, x2b, y2b, _, bhb = v_bars[b]
        if x1a > x1b:
            x1a, y1a, x2a, y2a, bha, x1b, y1b, x2b, y2b, bhb = x1b, y1b, x2b, y2b, bhb, x1a, y1a, x2a, y2a, bha
        h_gap = x1b - x2a
        v_overlap = min(y2a, y2b) - max(y1a, y1b)
        if 1 <= h_gap <= 7 and (v_overlap / min(bha, bhb)) >= 0.65 and (min(bha, bhb) / max(bha, bhb)) >= 0.55:
            cand_pairs.append((h_gap, a, b, min(x1a, x1b), min(y1a, y1b), max(x2a, x2b), max(y2a, y2b)))

cand_pairs.sort(key=lambda t: t[0])
used_bars, mosfets = set(), []
for _, a, b, x1, y1, x2, y2 in cand_pairs:
    if a in used_bars or b in used_bars:
        continue
    used_bars.update([a, b])
    mosfets.append((x1, y1, x2, y2))

mosfets.sort(key=lambda box: (box[1] // 40, box[0]))
for idx, box in enumerate(mosfets, 1):
    components.append({"id": f"MOS_{idx}", "type": "MOSFET", "box": box})

# (B) 電容
horiz_cap = cv2.morphologyEx(roi_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (10, 1)))
num_h, _, stats_h, _ = cv2.connectedComponentsWithStats(horiz_cap, connectivity=8)
h_bars = [(i, s[0], s[1], s[0]+s[2], s[1]+s[3], s[2], s[3])
          for i, s in enumerate(stats_h[1:], 1) if 10 <= s[2] <= 24 and s[3] <= 5]

used_h, cap_idx = set(), 0
for a in range(len(h_bars)):
    for b in range(a + 1, len(h_bars)):
        if a in used_h or b in used_h:
            continue
        _, x1a, y1a, x2a, y2a, bwa, _ = h_bars[a]
        _, x1b, y1b, x2b, y2b, bwb, _ = h_bars[b]
        if y1a > y1b:
            x1a, y1a, x2a, y2a, bwa, x1b, y1b, x2b, y2b, bwb = x1b, y1b, x2b, y2b, bwb, x1a, y1a, x2a, y2a, bwa
        v_gap = y1b - y2a
        h_overlap = min(x2a, x2b) - max(x1a, x1b)
        if 2 <= v_gap <= 8 and (h_overlap / min(bwa, bwb)) >= 0.75 and (min(bwa, bwb) / max(bwa, bwb)) >= 0.80:
            cx = (min(x1a, x1b) + max(x2a, x2b)) // 2
            has_top = np.any(roi_bin[max(0, y1a - 7):max(0, y1a - 1), max(0, cx - 2):min(rw, cx + 3)] > 0)
            has_bot = np.any(roi_bin[min(rh, y2b + 2):min(rh, y2b + 8), max(0, cx - 2):min(rw, cx + 3)] > 0)
            if has_top and has_bot:
                used_h.update([a, b])
                cap_idx += 1
                components.append({"id": f"CAP_{cap_idx}", "type": "Capacitor",
                                   "box": (min(x1a, x1b), y1a, max(x2a, x2b), y2b)})

# (C) 電流源（排除與 MOSFET 重疊的假圓）
def boxes_overlap(b1, b2, margin=5):
    return not (b1[2] + margin < b2[0] or b1[0] - margin > b2[2] or
                b1[3] + margin < b2[1] or b1[1] - margin > b2[3])

blur = cv2.GaussianBlur(gray, (3, 3), 0)
circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20,
                           param1=100, param2=18, minRadius=7, maxRadius=16)
if circles is not None:
    src_idx = 0
    for c in np.round(circles[0, :]).astype(int):
        cx, cy, r = int(c[0]), int(c[1]), int(c[2])
        cbox = (max(0, cx - r), max(0, cy - r), min(rw, cx + r), min(rh, cy + r))
        if any(boxes_overlap(cbox, mbox, margin=5) for mbox in mosfets):
            continue
        has_top = np.any(roi_bin[max(0, cy - r - 6):max(0, cy - r), max(0, cx - 3):min(rw, cx + 4)] > 0)
        has_bot = np.any(roi_bin[min(rh, cy + r):min(rh, cy + r + 6), max(0, cx - 3):min(rw, cx + 4)] > 0)
        if has_top and has_bot:
            src_idx += 1
            components.append({"id": f"ISRC_{src_idx}", "type": "CurrentSource", "box": cbox})

# 3. 挖空元件本體，計算初步連通節點
pad = 2
masked_wires = roi_wires.copy()
for comp in components:
    x1, y1, x2, y2 = comp["box"]
    masked_wires[max(0, y1 - pad):min(rh, y2 + pad), max(0, x1 - pad):min(rw, x2 + pad)] = 0

num_n, labels, stats_n, _ = cv2.connectedComponentsWithStats(masked_wires, connectivity=8)
valid_ids = {i for i in range(1, num_n) if stats_n[i, cv2.CC_STAT_AREA] >= 15}
valid_list = list(valid_ids)

parent = {i: i for i in valid_ids}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

def get_nets_in(rx1, ry1, rx2, ry2):
    ry1_c, ry2_c = max(0, ry1), min(rh, ry2)
    rx1_c, rx2_c = max(0, rx1), min(rw, rx2)
    if ry1_c >= ry2_c or rx1_c >= rx2_c:
        return set()
    patch = labels[ry1_c:ry2_c, rx1_c:rx2_c]
    return {int(v) for v in np.unique(patch) if int(v) in valid_ids}

def get_horiz_nets_and_y(rx1, ry1, rx2, ry2):
    ry1_c, ry2_c = max(0, ry1), min(rh, ry2)
    rx1_c, rx2_c = max(0, rx1), min(rw, rx2)
    if ry1_c >= ry2_c or rx1_c >= rx2_c:
        return set(), []
    sub_lbl = labels[ry1_c:ry2_c, rx1_c:rx2_c]
    sub_h = horiz[ry1_c:ry2_c, rx1_c:rx2_c]
    mask = (sub_h > 0) & np.isin(sub_lbl, valid_list)
    ys_rel, _ = np.where(mask)
    nets = {int(v) for v in np.unique(sub_lbl[mask])}
    return nets, [ry1_c + int(y) for y in ys_rel]

# 4. 依閘極位置精準掃描 S/D 通道側（水平延伸 12px 跨過源極箭頭缺口）
raw_pins = {}
merged_events = []
REACH = 12

for comp in components:
    cid = comp["id"]
    ctype = comp["type"]
    x1, y1, x2, y2 = comp["box"]
    mx1, my1, mx2, my2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    cy = (y1 + y2) // 2

    if ctype == "MOSFET":
        # 先定位中央純水平閘極線及其實際 Y 座標範圍
        left_h, ly = get_horiz_nets_and_y(mx1 - 6, cy - 4, mx1 + 1, cy + 5)
        right_h, ry = get_horiz_nets_and_y(mx2 - 1, cy - 4, mx2 + 6, cy + 5)

        if left_h and right_h:
            all_h = list(left_h | right_h)
            for nxt in all_h[1:]:
                union(all_h[0], nxt)
            merged_events.append(f"{cid} 偵測到中央水平穿透線，合併節點 {all_h}")

        gate_set = left_h | right_h
        g_ys = ly + ry
        g_ymin = min(g_ys) if g_ys else (cy - 2)
        g_ymax = max(g_ys) if g_ys else (cy + 2)

        # 決定要掃描哪一側的 S/D 腳位（單側閘極只掃對面通道側，避免誤碰閘極轉折線）
        scan_left = not (left_h and not right_h)
        scan_right = not (right_h and not left_h)

        top_set = get_nets_in(mx1, my1 - 6, mx2, my1 + 1)
        bot_set = get_nets_in(mx1, my2 - 1, mx2, my2 + 6)

        if scan_left:
            top_set |= get_nets_in(mx1 - REACH, my1 - 4, mx1 + 1, g_ymin - 2)
            bot_set |= get_nets_in(mx1 - REACH, g_ymax + 2, mx1 + 1, my2 + 4)
        if scan_right:
            top_set |= get_nets_in(mx2 - 1, my1 - 4, mx2 + REACH, g_ymin - 2)
            bot_set |= get_nets_in(mx2 - 1, g_ymax + 2, mx2 + REACH, my2 + 4)

        raw_pins[cid] = {"TOP": top_set, "BOT": bot_set, "G": gate_set}
    else:
        top_set = get_nets_in(mx1 - 2, my1 - 6, mx2 + 2, my1 + 1)
        bot_set = get_nets_in(mx1 - 2, my2 - 1, mx2 + 2, my2 + 6)
        raw_pins[cid] = {"TOP": top_set, "BOT": bot_set}

# 5. 重新命名合併後的獨立節點
root_to_members = {}
for nid in valid_ids:
    root_to_members.setdefault(find(nid), []).append(nid)

root_roles = {r: set() for r in root_to_members}
for cid, pmap in raw_pins.items():
    for role, nset in pmap.items():
        for n in nset:
            root_roles[find(n)].add((cid, role))

net_names = {}
# VDD：連到 >= 2 顆 MOSFET TOP 的電源軌
vdd_cands = [r for r, roles in root_roles.items()
             if sum(1 for c, rl in roles if c.startswith("MOS_") and rl == "TOP") >= 2]
if vdd_cands:
    net_names[vdd_cands[0]] = "VDD"

# GND：只連到元件 BOT 腳位
for r, roles in root_roles.items():
    if r not in net_names and roles and all(rl == "BOT" for _, rl in roles):
        net_names[r] = "GND"

# V_BIAS：連接到 >= 2 顆 MOSFET 閘極的偏壓線
for r, roles in root_roles.items():
    if r not in net_names and sum(1 for c, rl in roles if c.startswith("MOS_") and rl == "G") >= 2:
        net_names[r] = "V_BIAS"

# 其餘訊號節點依「由左到右」排序命名（自動對應 Vin, X, Y, Vout）
remaining = [r for r in root_to_members if r not in net_names]
def mean_x(r):
    mask = np.isin(labels, root_to_members[r])
    xs = np.where(mask)[1]
    return float(np.mean(xs)) if len(xs) > 0 else 0.0
remaining.sort(key=mean_x)
for idx, r in enumerate(remaining, 1):
    net_names[r] = f"NET_{idx}"

# 6. 輸出精準元件與腳位連線表
connections = []
final_comps = []

print("========== OpenCV 拓樸萃取報告 (v3 完整腳位版) ==========")
print(f"偵測到元件數: {len(components)} | 獨立訊號節點數: {len(remaining)} (另含 VDD, V_BIAS, GND)")
for ev in merged_events:
    print(f"  [穿透合併] {ev}")

print("\n========== 自動萃取元件與腳位連線 ==========")
empty_pin_count = 0
for comp in components:
    cid, ctype, pmap = comp["id"], comp["type"], raw_pins[comp["id"]]
    resolve = lambda nset: sorted({net_names[find(n)] for n in nset})

    if ctype == "MOSFET":
        t_nets, b_nets, g_nets = resolve(pmap["TOP"]), resolve(pmap["BOT"]), resolve(pmap["G"])
        mos_type = "PMOS" if "VDD" in t_nets else "NMOS"
        top_pin, bot_pin = ("S", "D") if mos_type == "PMOS" else ("D", "S")
        if not g_nets or not t_nets or not b_nets:
            empty_pin_count += 1
        final_comps.append({"id": cid, "type": mos_type, "value": None})
        print(f"  {cid:7s} ({mos_type}): G={g_nets} | {top_pin}={t_nets} | {bot_pin}={b_nets}")
        for net in g_nets: connections.append({"from": f"{cid}.G", "to": net})
        for net in t_nets: connections.append({"from": f"{cid}.{top_pin}", "to": net})
        for net in b_nets: connections.append({"from": f"{cid}.{bot_pin}", "to": net})
    else:
        t_nets, b_nets = resolve(pmap["TOP"]), resolve(pmap["BOT"])
        if not t_nets or not b_nets:
            empty_pin_count += 1
        val = "1 mA" if ctype == "CurrentSource" else "100 fF"
        final_comps.append({"id": cid, "type": ctype, "value": val})
        print(f"  {cid:7s} ({ctype:13s}): TOP={t_nets} | BOT={b_nets}")
        for net in t_nets: connections.append({"from": f"{cid}.PLUS", "to": net})
        for net in b_nets: connections.append({"from": f"{cid}.MINUS", "to": net})

print(f"\n懸空腳位元件數: {empty_pin_count} (0 代表全部接通)")

with open(ir_out_path, "w", encoding="utf-8") as f:
    json.dump({"source_image": "IMG_2808.jpeg", "extractor": "OpenCV_Geometric_Topology_v3",
               "components": final_comps, "connections": connections}, f, indent=2, ensure_ascii=False)

# 7. 繪製最終視覺化對照圖
panel_boxes = roi_img.copy()
type_colors = {"MOSFET": (0, 170, 0), "Capacitor": (210, 90, 0), "CurrentSource": (0, 110, 230)}
for comp in components:
    x1, y1, x2, y2 = comp["box"]
    cv2.rectangle(panel_boxes, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), type_colors[comp["type"]], 1)
    cv2.putText(panel_boxes, comp["id"], (x1 - 2, max(10, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, type_colors[comp["type"]], 1, cv2.LINE_AA)

panel_nets = cv2.addWeighted(roi_img, 0.22, np.full_like(roi_img, 255), 0.78, 0)
for comp in components:
    x1, y1, x2, y2 = comp["box"]
    cv2.rectangle(panel_nets, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (185, 185, 185), 1)

color_map = {
    "VDD": (0, 0, 230), "V_BIAS": (180, 0, 180), "GND": (90, 90, 90),
    "NET_1": (0, 110, 230), "NET_2": (0, 165, 0), "NET_3": (220, 100, 0), "NET_4": (210, 0, 130)
}
for r, members in root_to_members.items():
    name = net_names[r]
    color = color_map.get(name, (120, 60, 200))
    mask = np.isin(labels, members)
    panel_nets[mask] = color
    ys, xs = np.where(mask)
    if len(xs) > 0:
        cv2.putText(panel_nets, name, (int(np.mean(xs)) - 12, int(np.mean(ys)) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)

sep = np.full((rh, 8, 3), 200, dtype=np.uint8)
out_vis = os.path.join(out_dir, "IMG_2808_final_nets.png")
cv2.imwrite(out_vis, np.hstack([panel_boxes, sep, panel_nets]))
print(f"Circuit IR 已儲存至: {ir_out_path}")
print(f"最終節點視覺化圖已存至: {out_vis}")
