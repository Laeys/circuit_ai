import os
import time
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

model_id = "Qwen/Qwen3-VL-8B-Instruct"
img_path = os.path.expanduser("~/circuit_ai/images/IMG_2808.jpeg")
out_path = os.path.expanduser("~/circuit_ai/outputs/IMG_2808_v2.json")

print("1. 載入 Qwen3-VL-8B-Instruct 模型中...")
t0 = time.time()
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto"
)
print(f"模型載入完成，耗時: {time.time() - t0:.2f} 秒\n")

prompt = """You are an expert analog IC design engineer. Analyze this image and extract BOTH the text problem AND the circuit diagram simultaneously. Do NOT skip the circuit diagram even if text is present.

Strict Analog Circuit Rules:
1. Scan the schematic from left to right. Include ALL components (including leftmost bias/current-mirror transistors, current sources, capacitors, and GND). If two transistors share the same printed label (e.g., M3), distinguish them by role (e.g., M3_bias, M3).
2. Pin names MUST be English abbreviations: G (Gate), D (Drain), S (Source), PLUS, MINUS.
3. Supply Rail Rules:
   - PMOS transistors (arrow pointing inward at top) have their Source (S) tied to VDD, and Drain (D) pointing downward.
   - NMOS transistors (arrow pointing outward at bottom) have their Source (S) tied to GND, and Drain (D) pointing upward.
   - NEVER connect VDD directly to an NMOS Drain or Source.
4. Trace stage-to-stage connections carefully: check which node (such as X or Y) connects the Drains of one stage to the Gate (G) of the next stage.
5. List any wire or connection you cannot trace with 100% certainty in "uncertain_items".

Output strictly in JSON format:
{
  "problem_text": "full text and LaTeX equations",
  "components": [
    {"id": "M1", "type": "NMOS/PMOS/CurrentSource/Capacitor", "value": "1mA or null"}
  ],
  "connections": [
    {"from": "M2.S", "to": "VDD"}
  ],
  "uncertain_items": []
}
"""

print("2. 正在進行圖文雙軌辨識 (IMG_2808)...")
t1 = time.time()
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": img_path},
            {"type": "text", "text": prompt},
        ],
    }
]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt"
).to(model.device)

generated_ids = model.generate(**inputs, max_new_tokens=1800)
generated_ids_trimmed = [
    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)[0]

print(f"分析完成，推論耗時: {time.time() - t1:.2f} 秒\n")
print(output_text)

with open(out_path, "w", encoding="utf-8") as f:
    f.write(output_text)
print(f"\n已儲存至: {out_path}")
