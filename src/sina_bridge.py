import argparse, json, math, os, re, cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--circuit_info", required=True)
ap.add_argument("--ocr_json", default=None)
ap.add_argument("--out_dir", required=True)
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

raw = cv2.imread(args.image)
if raw is None:
    raise FileNotFoundError(f"Cannot read image: {args.image}")
oh, ow = raw.shape[:2]
rh = 320
scale = rh / float(oh)
rw = int(round(ow * scale))
roi = cv2.resize(raw, (rw, rh), interpolation=cv2.INTER_AREA)
gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
_, bimg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

horiz = cv2.morphologyEx(bimg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (14, 1)))
vert = cv2.morphologyEx(bimg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 14)))
wires = cv2.bitwise_or(horiz, vert)

with open(args.circuit_info, encoding="utf-8") as f:
    yolo_items = json.load(f)

comps = []
mw = wires.copy()
pad = 2
for item in yolo_items:
    x1, y1, x2, y2 = item["bounding_box"]
    sbox = (int(round(x1*scale)), int(round(y1*scale)), int(round(x2*scale)), int(round(y2*scale)))
    comps.append({"id": item["id"], "label": item["label"], "sbox": sbox, "raw_box": item["bounding_box"]})
    mw[max(0, sbox[1]-pad):min(rh, sbox[3]+pad), max(0, sbox[0]-pad):min(rw, sbox[2]+pad)] = 0

num_n, labels, sn, _ = cv2.connectedComponentsWithStats(mw, connectivity=8)
valid_blobs = {i for i in range(1, num_n) if sn[i, cv2.CC_STAT_AREA] >= 10}

def nets_in(x1, y1, x2, y2):
    p = labels[max(0, y1):min(rh, y2), max(0, x1):min(rw, x2)]
    return sorted({int(v) for v in np.unique(p) if int(v) in valid_blobs}) if p.size else []

def uniq(seq):
    out = []
    for x in seq:
        if x not in out:
            out.append(x)
    return out
gnd_blobs = set()
raw_pins = {}
R = 8
for c in comps:
    cid, lbl, (x1, y1, x2, y2) = c["id"], c["label"], c["sbox"]
    mx1, my1, mx2, my2, cy = x1-pad, y1-pad, x2+pad, y2+pad, (y1+y2)//2
    if lbl == "GND":
        hits = nets_in(mx1-R, my1-R, mx2+R, my2+R)
        gnd_blobs.update(hits)
    elif "MOSFET" in lbl:
        lh_p = labels[max(0, cy-7):min(rh, cy+8), max(0, mx1-R):min(rw, mx1+1)][horiz[max(0, cy-7):min(rh, cy+8), max(0, mx1-R):min(rw, mx1+1)] > 0]
        rh_p = labels[max(0, cy-7):min(rh, cy+8), max(0, mx2-1):min(rw, mx2+R)][horiz[max(0, cy-7):min(rh, cy+8), max(0, mx2-1):min(rw, mx2+R)] > 0]
        lh = sorted({int(v) for v in np.unique(lh_p) if int(v) in valid_blobs})
        rh_n = sorted({int(v) for v in np.unique(rh_p) if int(v) in valid_blobs})
        ts = nets_in(mx1, my1-R, mx2, my1+1)
        bs = nets_in(mx1, my2-1, mx2, my2+R)
        if not (lh and not rh_n):
            ts += nets_in(mx1-12, my1-4, mx1+1, cy-3)
            bs += nets_in(mx1-12, cy+3, mx1+1, my2+4)
        if not (rh_n and not lh):
            ts += nets_in(mx2-1, my1-4, mx2+12, cy-3)
            bs += nets_in(mx2-1, cy+3, mx2+12, my2+4)
        raw_pins[cid] = {"G": uniq(lh + rh_n), "D": uniq(ts), "S": uniq(bs)}
    else:
        all_p = uniq(
            nets_in(mx1-2, my1-R, mx2+2, my1+1) +
            nets_in(mx1-2, my2-1, mx2+2, my2+R) +
            nets_in(mx1-R, my1-2, mx1+1, my2+2) +
            nets_in(mx2-1, my1-2, mx2+R, my2+2)
        )
        raw_pins[cid] = {"P1": all_p[:1], "P2": all_p[1:2]}

used_blobs = {b for pm in raw_pins.values() for bs in pm.values() for b in bs}
net_names = {b: "0" for b in gnd_blobs}

comp_names = {}
if args.ocr_json and os.path.exists(args.ocr_json):
    with open(args.ocr_json, encoding="utf-8") as f:
        ocr = json.load(f)
    for cid, items in ocr.get("text_by_component", {}).items():
        good = [t for t in items if t.get("confidence", 0) >= 0.85 and re.match(r"^[A-Za-z][A-Za-z0-9_]{0,6}$", t.get("text", ""))]
        good = [t for t in good if t["text"].upper() not in {"GND", "VDD", "VCC", "VIN", "VOUT", "VB"}]
        if good:
            good.sort(key=lambda t: t.get("distance", 999))
            comp_names[cid] = good[0]["text"]
    for t in ocr.get("text_with_confidence", []):
        txt = t.get("text", "")
        if t.get("confidence", 0) >= 0.85 and re.match(r"^(VDD|VCC|Vin|Vout|Vb|Vbias)$", txt, re.I):
            cx, cy = t["center"][0]*scale, t["center"][1]*scale
            best_b, best_d = None, 55.0
            for b in used_blobs:
                if b in net_names: continue
                ys, xs = np.where(labels == b)
                if len(xs):
                    d = float(np.min(np.hypot(xs - cx, ys - cy)))
                    if d < best_d: best_b, best_d = b, d
            if best_b is not None and txt not in net_names.values():
                net_names[best_b] = txt

top_cands = [b for b in used_blobs if b not in net_names and any(b in pm.get("P1", []) or b in pm.get("D", []) for pm in raw_pins.values())]
if "VDD" not in net_names.values() and top_cands:
    top_cands.sort(key=lambda b: sn[b, cv2.CC_STAT_TOP])
    if sn[top_cands[0], cv2.CC_STAT_TOP] <= min(c["sbox"][1] for c in comps):
        net_names[top_cands[0]] = "VDD"

rem = sorted([b for b in used_blobs if b not in net_names], key=lambda b: sn[b, cv2.CC_STAT_LEFT])
for i, b in enumerate(rem, 1):
    net_names[b] = f"NET_{i}"

errors, ir_comps, sp_lines = [], [], ["* Auto-generated by SINA + circuit_ai Bridge"]
for c in comps:
    cid, lbl = c["id"], c["label"]
    if lbl == "GND": continue
    sname = comp_names.get(cid, cid)
    pm = {k: [net_names[b] for b in v if b in net_names] for k, v in raw_pins[cid].items()}
    ir_comps.append({"id": cid, "name": sname, "type": lbl, "pins": pm})
    if "MOSFET" in lbl:
        if not (pm["G"] and pm["D"] and pm["S"]):
            errors.append(f"{cid}: missing pin {pm}")
        else:
            sp_lines.append(f"M_{sname} {pm['D'][0]} {pm['G'][0]} {pm['S'][0]} 0 NMOS_MODEL W=20u L=0.18u")
    else:
        if not (pm["P1"] and pm["P2"]):
            errors.append(f"{cid}: missing pin {pm}")
        elif lbl == "Resistor":
            prefix = "" if sname.upper().startswith("R") else "R_"
            sp_lines.append(f"{prefix}{sname} {pm['P1'][0]} {pm['P2'][0]} 1k")
        elif lbl == "Capacitor":
            prefix = "" if sname.upper().startswith("C") else "C_"
            sp_lines.append(f"{prefix}{sname} {pm['P1'][0]} {pm['P2'][0]} 100fF")
        else:
            sp_lines.append(f"X_{sname} {pm['P1'][0]} {pm['P2'][0]} {lbl}")

if net_names.get(top_cands[0] if top_cands else -1) == "VDD":
    sp_lines.insert(1, "VDD VDD 0 DC 1.8V")
sp_lines += [".model NMOS_MODEL NMOS (LEVEL=1 VT0=0.4 KP=200u)", ".op", ".end"]

status = "VERIFIED" if not errors else "NEEDS_REVIEW"
sp_text = "\n".join(sp_lines)
with open(os.path.join(args.out_dir, "bridge_verified.sp"), "w", encoding="utf-8") as f:
    f.write(sp_text)

pbox = roi.copy()
for c in comps:
    x1, y1, x2, y2 = c["sbox"]
    cv2.rectangle(pbox, (x1, y1), (x2, y2), (220, 110, 0), 1)
    cv2.putText(pbox, comp_names.get(c["id"], c["id"]), (x1, max(10, y1-3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 110, 0), 1, cv2.LINE_AA)
pnet = cv2.addWeighted(roi, 0.25, np.full_like(roi, 255), 0.75, 0)
pal = [(0, 110, 230), (0, 165, 0), (220, 100, 0), (180, 0, 180), (0, 150, 170)]
for i, b in enumerate(used_blobs):
    nm = net_names[b]
    col = (0, 0, 230) if nm == "VDD" else ((80, 80, 80) if nm == "0" else pal[i % len(pal)])
    m = (labels == b)
    pnet[m] = col
    ys, xs = np.where(m)
    if len(xs):
        cv2.putText(pnet, nm, (int(np.mean(xs))-10, int(np.mean(ys))-3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
vis_path = os.path.join(args.out_dir, "bridge_nets.png")
cv2.imwrite(vis_path, np.hstack([pbox, np.full((rh, 8, 3), 200, np.uint8), pnet]))

res_obj = {"status": status, "components_count": len(ir_comps), "errors": errors, "components": ir_comps, "spice_netlist": sp_text, "debug_image": vis_path}
with open(os.path.join(args.out_dir, "bridge_result.json"), "w", encoding="utf-8") as f:
    json.dump(res_obj, f, indent=2, ensure_ascii=False)
print(json.dumps({"status": status, "components": len(ir_comps), "errors": errors}, ensure_ascii=False))
