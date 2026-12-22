import json, os, subprocess, sys

base = os.path.expanduser("~/circuit_ai")
steps = [
    "src/test_opencv_topology.py",
    "src/validate_ir.py",
    "src/export_spice.py",
]

for s in steps:
    p = os.path.join(base, s)
    r = subprocess.run([sys.executable, p], capture_output=True, text=True)
    if r.returncode != 0:
        print(json.dumps({"status": "ERROR", "step": s, "detail": r.stderr}, ensure_ascii=False))
        sys.exit(1)

with open(os.path.join(base, "outputs/IMG_2808_verified_ir.json"), encoding="utf-8") as f:
    ir = json.load(f)
with open(os.path.join(base, "outputs/IMG_2808_verified.sp"), encoding="utf-8") as f:
    sp_text = f.read()

out = {
    "status": ir.get("validation_status", "UNKNOWN"),
    "components_count": len(ir.get("components", [])),
    "connections_count": len(ir.get("connections", [])),
    "errors": ir.get("validation_errors", []),
    "debug_image": os.path.join(base, "outputs/opencv_debug/IMG_2808_final_nets.png"),
    "sp_file": os.path.join(base, "outputs/IMG_2808_verified.sp"),
    "spice_netlist": sp_text,
}
out_path = os.path.join(base, "outputs/web_result.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print(f"OK -> {out_path} (status={out['status']}, comps={out['components_count']})")
