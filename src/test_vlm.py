import os
import time
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

model_id = "Qwen/Qwen3-VL-8B-Instruct"
image_path = os.path.expanduser("~/circuit_ai/images/IMG_2808.jpeg")

print("1. 正在載入處理器與 Qwen3-VL-8B-Instruct 模型（首次執行需下載約 17GB，請稍候）...")
t0 = time.time()
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto"
)
print(f"模型載入完成，耗時: {time.time() - t0:.2f} 秒\n")

prompt = """你是一位專業的電子學與電路分析工程師。請仔細檢視這張電路圖，辨識圖中的所有電子元件、數值標籤與節點連接關係。
請嚴格依照以下 JSON 格式輸出結果，不要自行猜測看不清楚的連線，若有不確定的部分請列入 uncertain_items：

{
  "components": [
    {"id": "元件代號(如 M1, R1)", "type": "元件類型(如 NMOS, PMOS, Capacitor, CurrentSource)", "value": "數值或 null"}
  ],
  "connections": [
    {"from": "元件A.腳位", "to": "元件B.腳位或節點名稱"}
  ],
  "uncertain_items": ["列出任何無法百分之百確定的接線或標籤"]
}
"""

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": prompt},
        ],
    }
]

print("2. 正在分析電路圖...")
t1 = time.time()
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
).to(model.device)

generated_ids = model.generate(**inputs, max_new_tokens=1500)
generated_ids_trimmed = [
    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)[0]

print(f"分析完成，推論耗時: {time.time() - t1:.2f} 秒\n")
print("========== 辨識結果 ==========")
print(output_text)

output_file = os.path.expanduser("~/circuit_ai/outputs/IMG_2808_result.txt")
with open(output_file, "w", encoding="utf-8") as f:
    f.write(output_text)
print(f"\n結果已儲存至: {output_file}")
