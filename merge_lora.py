"""
Слияние LoRA-адаптера (результат main_lora.py) с базовой моделью в обычную модель Hugging Face.

  python merge_lora.py --adapter checkpoints_lora/best --out merged_hf
  python merge_lora.py --adapter checkpoints_lora/best --out merged_hf --base D:\\models\\Qwen3-1.7B-Base   # база лежит в другом месте
  python merge_lora.py --adapter checkpoints_lora/best --out merged_hf --merge-dtype float16             # мало оперативной памяти

Сливается в fp32 (так точнее: поправка адаптера мала и в fp16 частично теряется при округлении), сохраняется в fp16.
Требуется peft и transformers; GPU не нужна (4B в fp32 занимает ~16 ГБ оперативной памяти, 1.7B ~7 ГБ).
Скрипт проверяет, что слитая модель даёт те же логиты, что база с адаптером.

Дальше: GGUF для llama.cpp (Vulkan-сборка работает на RX 7700S):
  git clone --depth 1 https://github.com/ggml-org/llama.cpp
  pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
  python llama.cpp/convert_hf_to_gguf.py merged_hf --outfile bot-f16.gguf --outtype f16
  llama-quantize bot-f16.gguf bot-Q8_0.gguf Q8_0         # почти без потерь, ~1 байт на параметр
  llama-quantize bot-f16.gguf bot-Q4_K_M.gguf Q4_K_M     # вдвое меньше и быстрее, качество чуть ниже
  llama-server -m bot-Q8_0.gguf -ngl 99 --port 8080      # -ngl 99 = все слои на GPU
Готовые бинарники llama-bNNNN-bin-win-vulkan-x64.zip берутся на странице релизов llama.cpp, собирать самому не нужно;
llama-quantize и llama-server лежат в том же архиве. Промпт для бота отправляйте «сырым» текстом (ChatML, собранный
нашим кодом) на /completion, а не через /v1/chat/completions: встроенный шаблон Qwen3 другой.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16, "fp16": torch.float16,
          "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}
IM_END = "<|im_end|>"
PROBE = ("<|im_start|>system\nТы — участник дружеского чата. Участники чата: Петя, Маша.<|im_end|>\n"
         "<|im_start|>user\nПетя: го вечером в катку?\nМаша → Петя: я за, только после семи<|im_end|>\n"
         "<|im_start|>assistant\nхорошо, тогда в восемь собираемся<|im_end|>")


def version_tuple(v):
    m = re.match(r"(\d+)\.(\d+)", v)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def load_base(path, dtype):
    kw = "dtype" if version_tuple(transformers.__version__) >= (4, 56) else "torch_dtype"
    return AutoModelForCausalLM.from_pretrained(path, **{kw: dtype}).to(dtype)


@torch.no_grad()
def logits_of(model, ids):
    return model(input_ids=ids, use_cache=False).logits.float()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="папка адаптера (checkpoints_lora/best)")
    ap.add_argument("--out", required=True, help="куда сохранить слитую модель")
    ap.add_argument("--base", default=None, help="базовая модель (папка или id на Hugging Face); по умолчанию из adapter_config.json")
    ap.add_argument("--merge-dtype", default="float32", choices=sorted(DTYPES), help="точность, в которой складываются веса")
    ap.add_argument("--save-dtype", default="float16", choices=sorted(DTYPES), help="точность сохранённой модели")
    ap.add_argument("--device", default="cpu", help="cpu или cuda")
    ap.add_argument("--no-verify", action="store_true", help="не сравнивать логиты до и после слияния")
    args = ap.parse_args()

    try:
        from peft import PeftModel
    except ImportError:
        sys.exit("Нужен пакет peft: pip install peft")

    adapter = Path(args.adapter)
    cfg_path = adapter / "adapter_config.json"
    if not cfg_path.exists():
        sys.exit(f"В {adapter} нет adapter_config.json: укажите папку best/ из main_lora.py")
    base_path = args.base or json.loads(cfg_path.read_text(encoding="utf-8")).get("base_model_name_or_path")
    if not base_path:
        sys.exit("В adapter_config.json нет пути к базе: укажите --base")
    out = Path(args.out)
    merge_dtype, save_dtype = DTYPES[args.merge_dtype], DTYPES[args.save_dtype]

    tok_src = adapter if (adapter / "tokenizer.json").exists() or (adapter / "tokenizer_config.json").exists() else base_path
    tok = AutoTokenizer.from_pretrained(tok_src)
    im_end = tok.convert_tokens_to_ids(IM_END)

    print(f"база: {base_path} ({args.merge_dtype}) | адаптер: {adapter}")
    base = load_base(base_path, merge_dtype).to(args.device)
    model = PeftModel.from_pretrained(base, adapter).eval()

    ids = tok(PROBE, return_tensors="pt", add_special_tokens=False).input_ids.to(args.device)
    before = None if args.no_verify else logits_of(model, ids)

    merged = model.merge_and_unload().eval()
    if before is not None:
        after = logits_of(merged, ids)
        diff = (before - after).abs().max().item()
        scale = before.abs().max().item()
        agree = (before.argmax(-1) == after.argmax(-1)).float().mean().item()
        print(f"проверка слияния ({args.merge_dtype}): макс. расхождение логитов {diff:.2e} (масштаб логитов {scale:.1f}), "
              f"совпадение argmax {100 * agree:.1f}%")
        if merge_dtype == torch.float32:
            if diff > 1e-3 * scale or agree < 0.99:
                sys.exit("ОШИБКА: слитая модель не совпадает с базой+адаптером; модель не сохранена.")
        elif agree < 0.95:
            sys.exit(f"ОШИБКА: слияние в {args.merge_dtype} слишком грубое (argmax совпал на {100 * agree:.1f}%); "
                     f"используйте --merge-dtype float32. Модель не сохранена.")
        elif diff > 1e-2 * scale:
            print(f"ВНИМАНИЕ: слияние в {args.merge_dtype} даёт расхождение логитов заметно выше, чем в float32.")

    merged = merged.to(save_dtype)
    if before is not None and save_dtype != merge_dtype:
        saved = logits_of(merged, ids)
        agree = (before.argmax(-1) == saved.argmax(-1)).float().mean().item()
        print(f"после приведения к {args.save_dtype}: совпадение argmax {100 * agree:.1f}%, "
              f"макс. расхождение {(before - saved).abs().max().item():.2e}")

    merged.config.use_cache = True
    merged.generation_config.eos_token_id = [im_end] + ([tok.eos_token_id] if tok.eos_token_id not in (None, im_end) else [])
    merged.generation_config.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file()) / 2**30
    print(f"готово: {out} ({size:.2f} ГБ, {args.save_dtype}). Дальше: convert_hf_to_gguf.py (команды в начале этого файла).")


if __name__ == "__main__":
    main()