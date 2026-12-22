import json
import os

json_path = os.path.expanduser("~/circuit_ai/outputs/IMG_2808_v2.json")
ir_out_path = os.path.expanduser("~/circuit_ai/outputs/IMG_2808_verified_ir.json")

with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

comp_types = {c["id"]: c["type"] for c in data.get("components", [])}
connections = data.get("connections", [])

errors = []
valid_connections = []

# 建立節點集合以檢查電源短路
node_map = {}
for conn in connections:
    u, v = conn["from"], conn["to"]
    node_map.setdefault(u, set()).add(v)
    node_map.setdefault(v, set()).add(u)

for conn in connections:
    u, v = conn["from"], conn["to"]
    is_valid = True

    # 規則 1: 檢查極性與電源軌是否違規
    for pin, target in [(u, v), (v, u)]:
        if "." in pin:
            comp_id, term = pin.split(".", 1)
            ctype = comp_types.get(comp_id)
            if ctype == "PMOS" and term == "S" and target == "GND":
                errors.append(f"[極性錯誤] {pin} 連接到 GND（PMOS 源極應接 VDD 或偏壓）")
                is_valid = False
            if ctype == "NMOS" and term == "S" and target == "VDD":
                errors.append(f"[極性錯誤] {pin} 連接到 VDD（NMOS 源極應接 GND）")
                is_valid = False

    # 規則 2: 檢查電流源是否同時接到多顆不同電位的 Source 腳位 (Broadcast 幻覺)
    if "1mA" in (u, v):
        other = v if u == "1mA" else u
        if other.endswith(".S"):
            errors.append(f"[拓樸異常] 電流源 {u} -> {v} 疑似發生廣播連線幻覺，需由 OpenCV/人工確認")
            is_valid = False

    if is_valid:
        valid_connections.append(conn)

# 規則 3: 檢查是否有懸空未接線的元件
connected_comps = set()
for conn in valid_connections:
    for endpoint in (conn["from"], conn["to"]):
        connected_comps.add(endpoint.split(".")[0])

for cid, ctype in comp_types.items():
    if ctype not in ("Supply", "Node") and cid not in connected_comps:
        errors.append(f"[懸空元件] 元件 {cid} ({ctype}) 缺乏有效連線")

verified_ir = {
    "source_image": "IMG_2808.jpeg",
    "status": "NEEDS_HUMAN_OR_OPENCV_REVIEW" if errors else "VERIFIED",
    "components": data.get("components", []),
    "verified_connections": valid_connections,
    "flagged_errors": errors
}

with open(ir_out_path, "w", encoding="utf-8") as f:
    json.dump(verified_ir, f, indent=2, ensure_ascii=False)

print("========== 電路規則自動審查報告 ==========")
print(f"系統狀態: {verified_ir['status']}")
print(f"通過驗證連線數: {len(valid_connections)} / {len(connections)}")
print(f"自動攔截錯誤數: {len(errors)}\n")
for idx, err in enumerate(errors, 1):
    print(f"  {idx}. {err}")
print(f"\n安全標註版 Circuit IR 已儲存至: {ir_out_path}")
