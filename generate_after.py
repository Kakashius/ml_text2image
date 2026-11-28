"""генерация изображений «после»."""
import json
import os

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

import config

BEFORE_DIR = "before_training_outputs"
OUT_DIR = "after_training_outputs"
LORA_DIR = "lora_weights"
LORA_FILE = "pytorch_lora_weights.safetensors"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    assert torch.cuda.is_available(), "Нужен GPU (Runtime -> Change runtime type -> GPU)"

    with open(f"{BEFORE_DIR}/params.json", encoding="utf-8") as f:
        before = json.load(f)
    current = {
        "model": config.MODEL_ID, "seed": config.SEED,
        "num_inference_steps": config.NUM_INFERENCE_STEPS,
        "guidance_scale": config.GUIDANCE_SCALE,
        "size": [config.WIDTH, config.HEIGHT], "prompts": config.PROMPTS,
    }
    assert before == current, "Параметры в config.py изменились после генерации «до»"

    pipe = StableDiffusionPipeline.from_pretrained(
        config.MODEL_ID,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    ).to("cuda")
    pipe.load_lora_weights(LORA_DIR, weight_name=LORA_FILE)
    pipe.set_progress_bar_config(disable=True)
    print(f"LoRA загружена: {LORA_DIR}/{LORA_FILE}\n")

    diffs = []
    for n, prompt in enumerate(config.PROMPTS, start=1):
        generator = torch.Generator(device="cuda").manual_seed(config.SEED)
        image = pipe(
            prompt,
            num_inference_steps=config.NUM_INFERENCE_STEPS,
            guidance_scale=config.GUIDANCE_SCALE,
            height=config.HEIGHT,
            width=config.WIDTH,
            generator=generator,
        ).images[0]
        path = f"{OUT_DIR}/after_image_{n}.png"
        image.save(path)

        img_before = np.asarray(Image.open(f"{BEFORE_DIR}/before_image_{n}.png").convert("RGB"), dtype=np.float32)
        d = float(np.abs(img_before - np.asarray(image.convert("RGB"), dtype=np.float32)).mean())
        diffs.append(d)
        print(f"[{n:2d}/{len(config.PROMPTS)}] {path}  разница с «до»: {d:5.1f}/255  <- {prompt}")

    assert min(diffs) > 0.5, "Изображения «после» почти не отличаются от «до»: LoRA, вероятно, не подключена"

    params = dict(current, lora=f"{LORA_DIR}/{LORA_FILE}", lora_scale=1.0)
    with open(f"{OUT_DIR}/params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)
    print(f"\nСредняя разница «до/после»: {np.mean(diffs):.1f}/255. Параметры сохранены в {OUT_DIR}/params.json")


if __name__ == "__main__":
    main()
