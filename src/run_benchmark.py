import os
import time
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

model_id = "Qwen/Qwen3-VL-8B-Instruct"
img_dir = os.path.expanduser("~/circuit_ai/images")
out_dir = os.path.expanduser("~/circuit_ai/outputs")

print("1. 載入 Qwen3-VL-8B-Instruct 模型中...")
t0 = time.time()
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto"
)
print(f"模型載入完成，耗時: {time.time() - t0:.2f} 秒\n")

prompt = """You are an expert analog circuit engineer. Analyze this textbook image carefully.
1. If the image contains mathematical equations or text problems (without a circuit diagram), extract the exact problem text and clean LaTeX equations.
2. If the image contains a circuit diagram, extract all components, values, and exact pin-to-pin connections in JSON format.

Strict Circuit Rules for MOSFETs:
- Pin names MUST use English abbreviations: G (Gate), D (Drain), S (Source).
- For NMOS, Source (S) is typically at the bottom (arrow pointing outward, often tied to GND).
- For PMOS, Source (S) is typically at the top (arrow pointing inward, tied to VDD).
- Do NOT guess unclear wires; list any ambiguous connections in "uncertain_items".

Output Format (JSON):
{
  "type": "equation_problem OR circuit_diagram",
  "latex_text": "extracted text and LaTeX if applicable, else null",
  "components": [{"id": "M1", "type": "NMOS/PMOS/Resistor/Capacitor/CurrentSource", "value": "1mA or null"}],
  "connections": [{"from": "M1.D", "to": "M2.D or NodeName"}],
  "uncertain_items": []
}
"""

test_files = ["IMG_2807.jpeg", "IMG_2806.jpeg", "IMG_2808.jpeg"]

for fname in test_files:
    img_path = os.path.join(img_dir, fname)
    print(f"========== 正在測試: {fname} ==========")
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

    generated_ids = model.generate(**inputs, max_new_tokens=1500)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    print(f"耗時: {time.time() - t1:.2f} 秒")
    print(output_text)
    print("\n")

    save_path = os.path.join(out_dir, f"{fname.split('.')[0]}_benchmark.json")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(output_text)

print("三張圖片測試全部完成！")
