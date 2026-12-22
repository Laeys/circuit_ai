import os, json, cv2, numpy as np

img_path = os.path.expanduser("~/circuit_ai/images/CG_amp.png")
out_dir = os.path.expanduser("~/circuit_ai/outputs/opencv_debug")
ir_out = os.path.expanduser("~/circuit_ai/outputs/CG_amp_opencv_ir.json")
os.makedirs(out_dir, exist_ok=True)

raw = cv2.imread(img_path)
oh, ow = raw.shape[:2]
rh = 280
rw = int(round(ow * (rh / float(oh))))
roi = cv2.resize(raw, (rw, rh), interpolation=cv2.INTER_AREA)
gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
_, bimg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

horiz = cv2.morphologyEx(bimg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1)))
vert = cv2.morphologyEx(bimg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 13)))
wires = cv2.bitwise_or(horiz, vert)

comps = []
_, _, sv, _ = cv2.connectedComponentsWithStats(vert, connectivity=8)
vbars = [(i, s[0], s[1], s[0]+s[2], s[1]+s[3], s[3]) for i, s in enumerate(sv[1:], 1) if 14 <= s[3] <= 48 and s[2] <= 7]
pairs = []
for a in range(len(vbars)):
    for b in range(a+1, len(vbars)):
        _, x1a, y1a, x2a, y2a, ha = vbars[a]
        _, x1b, y1b, x2b, y2b, hb = vbars[b]
        if x1a > x1b:
            x1a, y1a, x2a, y2a, ha, x1b, y1b, x2b, y2b, hb = x1b, y1b, x2b, y2b, hb, x1a, y1a, x2a, y2a, ha
        gap = x1b - x2a
        ov = min(y2a, y2b) - max(y1a, y1b)
        if 1 <= gap <= 9 and ov / min(ha, hb) >= 0.65 and min(ha, hb) / max(ha, hb) >= 0.55:
            pairs.append((gap, a, b, min(x1a, x1b), min(y1a, y1b), max(x2a, x2b), max(y2a, y2b)))
pairs.sort()
used_v, mosfets = set(), []
for _, a, b, x1, y1, x2, y2 in pairs:
    if a in used_v or b in used_v: continue
    sides = sum([
        np.any(wires[max(0, y1-8):max(0, y1-1), max(0, x1-6):min(rw, x2+7)] > 0),
        np.any(wires[min(rh, y2+2):min(rh, y2+9), max(0, x1-6):min(rw, x2+7)] > 0),
        np.any(wires[max(0, y1):min(rh, y2), max(0, x1-8):max(0, x1-1)] > 0),
        np.any(wires[max(0, y1):min(rh, y2), min(rw, x2+2):min(rw, x2+9)] > 0)
    ])
    if sides >= 2:
        used_v.update([a, b])
        mosfets.append((x1, y1, x2, y2))
mosfets.sort(key=lambda b: (b[1]//40, b[0]))
for i, box in enumerate(mosfets, 1):
    comps.append({"id": f"MOS_{i}", "type": "MOSFET", "box": box, "orient": "V"})

hcap = cv2.morphologyEx(bimg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (10, 1)))
_, _, sh, _ = cv2.connectedComponentsWithStats(hcap, connectivity=8)
hbars = [(i, s[0], s[1], s[0]+s[2], s[1]+s[3], s[2]) for i, s in enumerate(sh[1:], 1) if 10 <= s[2] <= 32 and s[3] <= 6]
used_h, cap_boxes = set(), []
for a in range(len(hbars)):
    for b in range(a+1, len(hbars)):
        if a in used_h or b in used_h: continue
        _, x1a, y1a, x2a, y2a, wa = hbars[a]
        _, x1b, y1b, x2b, y2b, wb = hbars[b]
        if y1a > y1b:
            x1a, y1a, x2a, y2a, wa, x1b, y1b, x2b, y2b, wb = x1b, y1b, x2b, y2b, wb, x1a, y1a, x2a, y2a, wa
        vg = y1b - y2a
        ho = min(x2a, x2b) - max(x1a, x1b)
        if 2 <= vg <= 10 and ho / min(wa, wb) >= 0.70 and min(wa, wb) / max(wa, wb) >= 0.75:
            gp = bimg[y2a:y1b, max(x1a, x1b):min(x2a, x2b)]
            if gp.size > 0 and (1.0 - np.count_nonzero(gp)/float(gp.size)) < 0.65: continue
            cx = (min(x1a, x1b) + max(x2a, x2b)) // 2
            if np.any(bimg[max(0, y1a-8):max(0, y1a-1), max(0, cx-3):min(rw, cx+4)] > 0) and \
               np.any(bimg[min(rh, y2b+2):min(rh, y2b+9), max(0, cx-3):min(rw, cx+4)] > 0):
                used_h.update([a, b])
                cbox = (min(x1a, x1b), y1a, max(x2a, x2b), y2b)
                cap_boxes.append(cbox)
                comps.append({"id": f"CAP_{len(cap_boxes)}", "type": "Capacitor", "box": cbox, "orient": "V"})
wdil = cv2.dilate(wires, np.ones((2, 2), np.uint8), iterations=1)
res_img = cv2.morphologyEx(cv2.bitwise_and(bimg, cv2.bitwise_not(wdil)), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
_, _, sr, _ = cv2.connectedComponentsWithStats(res_img, connectivity=8)
rcnt = 0
for s in sr[1:]:
    rx, ry, rbw, rbh, rarea = int(s[0]), int(s[1]), int(s[2]), int(s[3]), int(s[4])
    rbox = (rx, ry, rx+rbw, ry+rbh)
    if rarea < 18 or any(not (rbox[2]+4 < b[0] or rbox[0]-4 > b[2] or rbox[3]+4 < b[1] or rbox[1]-4 > b[3]) for b in mosfets + cap_boxes):
        continue
    if 10 <= rbh <= 50 and 4 <= rbw <= 20 and rbh > rbw * 1.05:
        if np.any(vert[max(0, ry-7):max(0, ry+1), max(0, rx):min(rw, rx+rbw)] > 0) and \
           np.any(vert[min(rh, ry+rbh-1):min(rh, ry+rbh+7), max(0, rx):min(rw, rx+rbw)] > 0):
            rcnt += 1
            comps.append({"id": f"RES_{rcnt}", "type": "Resistor", "box": rbox, "orient": "V"})
    elif 10 <= rbw <= 50 and 4 <= rbh <= 20 and rbw > rbh * 1.05:
        if np.any(horiz[max(0, ry):min(rh, ry+rbh), max(0, rx-7):max(0, rx+1)] > 0) and \
           np.any(horiz[max(0, ry):min(rh, ry+rbh), min(rw, rx+rbw-1):min(rw, rx+rbw+7)] > 0):
            rcnt += 1
            comps.append({"id": f"RES_{rcnt}", "type": "Resistor", "box": rbox, "orient": "H"})

pad = 2
mw = wires.copy()
for c in comps:
    x1, y1, x2, y2 = c["box"]
    mw[max(0, y1-pad):min(rh, y2+pad), max(0, x1-pad):min(rw, x2+pad)] = 0
num_n, labels, sn, _ = cv2.connectedComponentsWithStats(mw, connectivity=8)
cand = {i for i in range(1, num_n) if sn[i, cv2.CC_STAT_AREA] >= 12}

def nets_in(x1, y1, x2, y2):
    p = labels[max(0, y1):min(rh, y2), max(0, x1):min(rw, x2)]
    return {int(v) for v in np.unique(p) if int(v) in cand} if p.size else set()

raw_pins = {}
for c in comps:
    cid, ct, ori, (x1, y1, x2, y2) = c["id"], c["type"], c["orient"], c["box"]
    mx1, my1, mx2, my2, cy = x1-pad, y1-pad, x2+pad, y2+pad, (y1+y2)//2
    if ct == "MOSFET":
        lh = {int(v) for v in np.unique(labels[max(0, cy-5):min(rh, cy+6), max(0, mx1-7):min(rw, mx1+1)][horiz[max(0, cy-5):min(rh, cy+6), max(0, mx1-7):min(rw, mx1+1)] > 0]) if int(v) in cand}
        rh_n = {int(v) for v in np.unique(labels[max(0, cy-5):min(rh, cy+6), max(0, mx2-1):min(rw, mx2+7)][horiz[max(0, cy-5):min(rh, cy+6), max(0, mx2-1):min(rw, mx2+7)] > 0]) if int(v) in cand}
        ts = nets_in(mx1, my1-7, mx2, my1+1)
        bs = nets_in(mx1, my2-1, mx2, my2+7)
        if not (lh and not rh_n):
            ts |= nets_in(mx1-12, my1-4, mx1+1, cy-3)
            bs |= nets_in(mx1-12, cy+3, mx1+1, my2+4)
        if not (rh_n and not lh):
            ts |= nets_in(mx2-1, my1-4, mx2+12, cy-3)
            bs |= nets_in(mx2-1, cy+3, mx2+12, my2+4)
        raw_pins[cid] = {"TOP": ts, "BOT": bs, "G": lh | rh_n}
    elif ori == "H":
        raw_pins[cid] = {"LEFT": nets_in(mx1-8, my1-2, mx1+1, my2+2), "RIGHT": nets_in(mx2-1, my1-2, mx2+8, my2+2)}
    else:
        raw_pins[cid] = {"TOP": nets_in(mx1-2, my1-8, mx2+2, my1+1), "BOT": nets_in(mx1-2, my2-1, mx2+2, my2+8)}

roles = {n: set() for n in cand}
for cid, pm in raw_pins.items():
    for rl, ns in pm.items():
        for n in ns: roles[n].add((cid, rl))
vids = {n for n, r in roles.items() if r}
nnames = {}
tops = sorted([n for n in vids if all(rl == "TOP" for _, rl in roles[n])], key=lambda n: sn[n, cv2.CC_STAT_TOP])
if tops: nnames[tops[0]] = "VDD"
for n in vids:
    if n not in nnames and all(rl == "BOT" for _, rl in roles[n]): nnames[n] = "GND"
rem = sorted([n for n in vids if n not in nnames], key=lambda n: sn[n, cv2.CC_STAT_LEFT])
for i, n in enumerate(rem, 1): nnames[n] = f"NET_{i}"

conns, fcomps, empty = [], [], 0
print(f"Total: {len(comps)} (MOS={len(mosfets)}, RES={rcnt}, CAP={len(cap_boxes)}) | Nets: {len(rem)}")
for c in comps:
    cid, ct, ori, pm = c["id"], c["type"], c["orient"], raw_pins[c["id"]]
    res = lambda s: sorted({nnames[n] for n in s if n in vids})
    if ct == "MOSFET":
        t, b, g = res(pm["TOP"]), res(pm["BOT"]), res(pm["G"])
        if not (t and b and g): empty += 1
        fcomps.append({"id": cid, "type": "NMOS", "value": None})
        print(f"  {cid}: G={g} D={t} S={b}")
        for x in g: conns.append({"from": f"{cid}.G", "to": x})
        for x in t: conns.append({"from": f"{cid}.D", "to": x})
        for x in b: conns.append({"from": f"{cid}.S", "to": x})
    else:
        k1, k2 = ("LEFT", "RIGHT") if ori == "H" else ("TOP", "BOT")
        a, b = res(pm[k1]), res(pm[k2])
        if not (a and b): empty += 1
        fcomps.append({"id": cid, "type": ct, "value": None})
        print(f"  {cid}: {k1}={a} {k2}={b}")
        for x in a: conns.append({"from": f"{cid}.P1", "to": x})
        for x in b: conns.append({"from": f"{cid}.P2", "to": x})
print(f"Empty pins: {empty}")

with open(ir_out, "w") as f:
    json.dump({"source_image": "CG_amp.png", "extractor": "OpenCV_Generalization_v4", "components": fcomps, "connections": conns}, f, indent=2)

pbox = roi.copy()
tcol = {"MOSFET": (0, 170, 0), "Capacitor": (210, 90, 0), "Resistor": (0, 120, 230)}
for c in comps:
    x1, y1, x2, y2 = c["box"]
    cv2.rectangle(pbox, (x1-2, y1-2), (x2+2, y2+2), tcol[c["type"]], 1)
    cv2.putText(pbox, c["id"], (x1-2, max(10, y1-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, tcol[c["type"]], 1, cv2.LINE_AA)
pnet = cv2.addWeighted(roi, 0.25, np.full_like(roi, 255), 0.75, 0)
for c in comps:
    x1, y1, x2, y2 = c["box"]
    cv2.rectangle(pnet, (x1-2, y1-2), (x2+2, y2+2), (185, 185, 185), 1)
pal = [(0, 110, 230), (0, 165, 0), (220, 100, 0), (180, 0, 180), (210, 0, 110), (0, 150, 170)]
for i, nid in enumerate(vids):
    nm = nnames[nid]
    col = (0, 0, 230) if nm == "VDD" else ((80, 80, 80) if nm == "GND" else pal[i % len(pal)])
    m = (labels == nid)
    pnet[m] = col
    ys, xs = np.where(m)
    if len(xs): cv2.putText(pnet, nm, (int(np.mean(xs))-10, int(np.mean(ys))-3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
cv2.imwrite(os.path.join(out_dir, "CG_amp_generalization.png"), np.hstack([pbox, np.full((rh, 8, 3), 200, np.uint8), pnet]))
print("Saved CG_amp_generalization.png")
