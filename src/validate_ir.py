import json
import os

ir_path = os.path.expanduser("~/circuit_ai/outputs/IMG_2808_opencv_ir.json")
verified_out_path = os.path.expanduser("~/circuit_ai/outputs/IMG_2808_verified_ir.json")

with open(ir_path, "r", encoding="utf-8") as f:
    data = json.load(f)

components = data.get("components", [])
connections = data.get("connections", [])
comp_types = {c["id"]: c["type"] for c in components}

errors = []
valid_connections = []
pin_nets = {c["id"]: {} for c in components}

for conn in connections:
    u, v = conn["from"], conn["to"]
    is_valid = True

    for pin, target in [(u, v), (v, u)]:
        if "." in pin:
            cid, term = pin.split(".", 1)
            ctype = comp_types.get(cid)
            pin_nets.setdefault(cid, {}).setdefault(term, set()).add(target)

            # 規則 1：MOSFET 供電極性檢查
            if ctype == "PMOS" and term == "S" and target == "GND":
                errors.append(f"[極性錯誤] {pin} 連接到 GND（PMOS 源極應接 VDD 或偏壓）")
                is_valid = False
            if ctype == "NMOS" and term == "S" and target == "VDD":
                errors.append(f"[極性錯誤] {pin} 連接到 VDD（NMOS 源極應接 GND）")
                is_valid = False

    if is_valid:
        valid_connections.append(conn)

# 規則 2：電流源廣播短路與電源直通檢查
for cid, ctype in comp_types.items():
    if ctype == "CurrentSource":
        all_targets = set().union(*pin_nets.get(cid, {}).values()) if pin_nets.get(cid) else set()
        source_pins = [t for t in all_targets if t.endswith(".S")]
        if len(source_pins) >= 2:
            errors.append(f"[拓樸異常] 電流源 {cid} 同時連向多個源極 {source_pins}，疑似廣播短路幻覺")
        if "VDD" in all_targets and "GND" in all_targets:
            errors.append(f"[供電異常] 電流源 {cid} 直接跨接於 VDD 與 GND 之間")

# 規則 3：完整腳位與懸空元件檢查
for cid, ctype in comp_types.items():
    connected_terms = set(pin_nets.get(cid, {}).keys())
    if ctype in ("PMOS", "NMOS"):
        missing = {"G", "D", "S"} - connected_terms
        if missing:
            errors.append(f"[懸空腳位] {cid} ({ctype}) 缺少腳位連線: {sorted(missing)}")
    elif ctype in ("Capacitor", "CurrentSource", "Resistor", "Inductor"):
        if len(connected_terms) < 2:
            errors.append(f"[懸空元件] {cid} ({ctype}) 兩端未完整接通")

status = "VERIFIED" if len(errors) == 0 else "NEEDS_HUMAN_OR_OPENCV_REVIEW"

print("========== Circuit IR 規則自動審查報告 (OpenCV 拓樸版) ==========")
print(f"資料來源: {data.get('extractor', 'Unknown')}")
print(f"系統狀態: {status}")
print(f"通過驗證連線數: {len(valid_connections)} / {len(connections)}")
print(f"自動攔截錯誤數: {len(errors)}")
if errors:
    for idx, err in enumerate(errors, 1):
        print(f"  {idx}. {err}")
else:
    print("  ✓ 所有元件極性、電源軌與腳位連通性皆符合類比電路物理規則！")

data["validation_status"] = status
data["validation_errors"] = errors
with open(verified_out_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"\n最終驗證版 Circuit IR 已儲存至: {verified_out_path}")
