import time
import torch
import torch_directml
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "checkpoints"

device = torch_directml.device()

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    local_files_only=True
)

model.to(device)
model.eval()

print("Model loaded on:", device)


while True:

    prompt = input("Ты: ")

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    start = time.time()

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.7,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.eos_token_id
        )

    elapsed = time.time() - start
    generated_tokens = output.shape[1] - inputs["input_ids"].shape[1]

    print("Квен: " + tokenizer.decode(output[0], skip_special_tokens=True))
    print(f"Скорость: {generated_tokens / elapsed:.2f} токенов/сек")