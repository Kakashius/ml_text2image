"""проверка и экспорт весов LoRA и генерация model card."""
import argparse
import json
import os

import torch
from safetensors.torch import load_file

import config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="lora_weights/pytorch_lora_weights.safetensors")
    p.add_argument("--log", default="training_log.json")
    p.add_argument("--meta", default="flickr8k_subset_metadata.json")
    p.add_argument("--out", default="lora_weights/README.md")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--expected_params_m", type=float, default=6.38, help="из вывода train_lora.py")
    p.add_argument("--train_minutes", type=float, default=89.8, help="из вывода train_lora.py")
    p.add_argument("--peak_mem_gb", type=float, default=4.8, help="из вывода train_lora.py")
    p.add_argument("--gpu", default="Google Colab GPU")
    return p.parse_args()


A_PATTERNS = ("lora_A", "lora_down", ".down.weight")
B_PATTERNS = ("lora_B", "lora_up", ".up.weight")


def check_weights(path, rank, expected_params_m):
    state = load_file(path)
    a_keys = [k for k in state if any(p in k for p in A_PATTERNS)]
    b_keys = [k for k in state if any(p in k for p in B_PATTERNS)]
    if not a_keys or len(a_keys) != len(b_keys):
        sample = "\n  ".join(list(state)[:5])
        raise AssertionError(
            f"Не найдены пары A/B (A: {len(a_keys)}, B: {len(b_keys)}). "
            f"Примеры ключей в файле:\n  {sample}"
        )

    n_params = sum(t.numel() for t in state.values())
    assert abs(n_params / 1e6 - expected_params_m) < 0.05, \
        f"Число параметров {n_params/1e6:.2f} M не совпадает с обучением ({expected_params_m} M)"
    assert all(torch.isfinite(t).all().item() for t in state.values()), "В весах есть NaN/Inf"
    ranks = {state[k].shape[0] for k in a_keys}
    assert ranks == {rank}, f"Неожиданные ранги: {ranks}"
    b_norm = sum(state[k].float().pow(2).sum().item() for k in b_keys) ** 0.5
    assert b_norm > 0, "Матрицы B нулевые: обучение не изменило веса"

    return {
        "n_tensors": len(state),
        "n_modules": len(a_keys),
        "n_params_m": n_params / 1e6,
        "dtypes": sorted({str(t.dtype) for t in state.values()}),
        "size_mb": os.path.getsize(path) / 1e6,
        "b_norm": b_norm,
    }


def log_summary(path):
    with open(path, encoding="utf-8") as f:
        log = json.load(f)
    steps = [r["step"] for r in log]
    losses = [r["loss"] for r in log]
    i_min = min(range(len(losses)), key=losses.__getitem__)
    i_max = max(range(len(losses)), key=losses.__getitem__)
    return {
        "n_records": len(log),
        "last_step": steps[-1],
        "start": losses[0],
        "min": losses[i_min], "min_step": steps[i_min],
        "max": losses[i_max], "max_step": steps[i_max],
        "final": losses[-1],
        "spikes": sum(l > 0.5 for l in losses),
    }


def main():
    args = parse_args()
    w = check_weights(args.weights, args.rank, args.expected_params_m)
    s = log_summary(args.log)

    card = f"""---
license: creativeml-openrail-m
base_model: {config.MODEL_ID}
library_name: diffusers
pipeline_tag: text-to-image
tags:
- text-to-image
- stable-diffusion
- lora
- diffusers
datasets:
- jxie/flickr8k
---
"""
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(card)

    print("Проверка весов пройдена")
    print(f"  Файл:            {args.weights} ({w['size_mb']:.1f} МБ)")
    print(f"  Тензоров:        {w['n_tensors']} ({w['n_modules']} LoRA-модулей, пары A/B)")
    print(f"  Параметров:      {w['n_params_m']:.2f} M, dtype: {', '.join(w['dtypes'])}")
    print(f"  Норма матриц B:  {w['b_norm']:.3f} (ненулевая, обучение изменило веса)")
    print("Сводка по логу")
    print(f"  Записей: {s['n_records']}, шаги 0..{s['last_step']}")
    print(f"  Старт {s['start']:.4f} | мин {s['min']:.4f} (шаг {s['min_step']}) | "
          f"макс {s['max']:.4f} (шаг {s['max_step']}) | финал {s['final']:.4f} | выше 0.5: {s['spikes']}")
    print(f"Model card сохранена: {args.out}")


if __name__ == "__main__":
    main()
