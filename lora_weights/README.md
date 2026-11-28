---
license: creativeml-openrail-m
base_model: stable-diffusion-v1-5/stable-diffusion-v1-5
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

# LoRA для Stable Diffusion 1.5, дообученная на подвыборке Flickr8k

LoRA-адаптер для генерации изображений по текстовому описанию (Text2Image).
Учебный проект (курсовая работа по машинному обучению). Цель: показать работоспособность
дообучения и генерации, а не достичь передового качества.

## Базовая модель

- `stable-diffusion-v1-5/stable-diffusion-v1-5`: Stable Diffusion 1.5 (CLIP ViT-L/14, VAE, UNet, DDPM).
- VAE и текстовый энкодер заморожены; обучаются только LoRA-матрицы в слоях внимания UNet.

## Данные

- Датасет: [jxie/flickr8k](https://huggingface.co/datasets/jxie/flickr8k) (8000 изображений, по 5 подписей).
  Условия использования Flickr8k смотрите у источника датасета.
- Использован сплит `train` (6000 изображений, 29 968 валидных пар «изображение-подпись» после очистки).
- Из пар случайно отобрано 20000 (seed 42), в обучении участвуют 15000 пар
  (5814 уникальных изображений: каждая подпись считается отдельной записью).
- Очистка подписей: удалены пустые, короче 3 слов и дубликаты внутри изображения; убраны пробелы
  перед знаками препинания; регистр приведён к нижнему.
- Изображения: RGB, resize и center-crop до 512x512. Исходные изображения не больше 500 px, поэтому слегка увеличены.

## Гиперпараметры

| Параметр | Значение |
|---|---|
| LoRA: rank / alpha / dropout | 32 / 64 / 0.05 |
| Целевые модули | `to_q`, `to_k`, `to_v`, `to_out.0` (UNet) |
| Обучаемые параметры | 6.38 M |
| Оптимизатор | AdamW (weight decay 0.01), постоянный LR 0.0001 |
| Gradient clipping | 1.0 |
| Размер батча | 2 |
| Шагов | 7500 (1 эпоха по 15000 парам) |
| Точность | fp16 (смешанная; параметры LoRA в fp32, GradScaler) |
| Функция потерь | MSE между предсказанным и реальным шумом |
| Seed | 42 |
| Оборудование | NVIDIA T4; время обучения 89.8 мин; пик памяти GPU 4.8 ГБ |

## Результаты обучения

Лосс текущего батча записывался каждые 100 шагов (без усреднения), 76 записей, `training_log.json`.

| Показатель | Значение |
|---|---|
| Шаг 0 | 0.7041 |
| Минимум | 0.0055 (шаг 5200) |
| Максимум | 0.7041 (шаг 0) |
| Шаг 7500 | 0.1697 |
| Записей с лоссом выше 0.5 | 4 |

## Использование

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16
).to("cuda")
pipe.load_lora_weights("lora_weights", weight_name="pytorch_lora_weights.safetensors")

image = pipe("a dog running on the beach", num_inference_steps=30,
             guidance_scale=7.5).images[0]
image.save("result.png")
```

Промпты для сравнения «до/после» (seed 42, 30 шагов, guidance 7.5):

1. Watercolor painting, a dog running on the beach, soft pastel colors
2. Digital illustration, a boy playing in the snow, bright lighting
3. Traditional oil painting, children playing in a park
4. Fantasy scene, a dog jumping through a glowing magical hoop
5. Close-up photo, a brown dog with a ball in its mouth
6. A man riding a bicycle down the street in soft morning light
7. Photograph of a skier jumping high above the mountains
8. Two girls playing on a trampoline, cinematic lighting
9. A group of people walking in a city street at night
10. A surfer riding a big wave at sunset
11. A woman reading a book on a park bench, vintage style
12. A skateboarder performing a trick in mid-air, sports photography

## Ограничения

- Flickr8k широкий и разнородный (люди, собаки, спорт, пейзажи), поэтому эффект LoRA более размытый,
  чем при обучении на узком домене.
- Подписи короткие и описательные; стилевые промпты (акварель, масло и др.) в данных почти не представлены.
- Небольшие исходные изображения (до 500 px), увеличенные до 512x512, дают более мягкую детализацию.
- Один проход по 15000 парам; лосс одного батча сильно шумит, по нему нельзя оценивать качество.
- Модель наследует ограничения и смещения Stable Diffusion 1.5 и условия её лицензии.
