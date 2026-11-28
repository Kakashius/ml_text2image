"""генерация эталонных изображений «до»."""
import json
import os

import torch
from diffusers import StableDiffusionPipeline

import config

OUT_DIR = "before_training_outputs"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    assert torch.cuda.is_available(), "Нужен GPU (Runtime -> Change runtime type -> GPU)"

    pipe = StableDiffusionPipeline.from_pretrained(
        config.MODEL_ID,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)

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
        path = f"{OUT_DIR}/before_image_{n}.png"
        image.save(path)
        print(f"[{n:2d}/{len(config.PROMPTS)}] {path}  <- {prompt}")

    params = {
        "model": config.MODEL_ID,
        "seed": config.SEED,
        "num_inference_steps": config.NUM_INFERENCE_STEPS,
        "guidance_scale": config.GUIDANCE_SCALE,
        "size": [config.WIDTH, config.HEIGHT],
        "prompts": config.PROMPTS,
    }
    with open(f"{OUT_DIR}/params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)
    print(f"\nГотово. Параметры сохранены в {OUT_DIR}/params.json")


if __name__ == "__main__":
    main()
