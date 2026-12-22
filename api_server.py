import json, os, shutil, subprocess, sys
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse

app = FastAPI()
BASE = os.path.expanduser("~/circuit_ai")
UPLOAD_DIR = os.path.join(BASE, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/analyze")
def analyze(file: UploadFile = File(None)):
    if file and file.filename:
        save_path = os.path.join(UPLOAD_DIR, os.path.basename(file.filename))
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    r = subprocess.run([sys.executable, os.path.join(BASE, "run_pipeline.py")], capture_output=True, text=True)
    if r.returncode != 0:
        return {"status": "ERROR", "detail": r.stderr or r.stdout}
    with open(os.path.join(BASE, "outputs/web_result.json"), encoding="utf-8") as f:
        data = json.load(f)
    data["debug_image_url"] = "/debug-image"
    return data

@app.get("/debug-image")
def debug_image():
    return FileResponse(os.path.join(BASE, "outputs/opencv_debug/IMG_2808_final_nets.png"))
