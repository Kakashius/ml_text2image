# Курсовая работа по дисциплине «Машинное обучение».

## Тема: генерация изображений на основе текстового описания на датасете Flickr8k.


### Просмотр результата работы (без запуска)

| Что смотреть                           | Где |
|----------------------------------------|---|
| Изображения «до» и «после»             | `before_training_outputs/`, `after_training_outputs/` |
| Список промптов и параметры генерации  | `config.py`, `after_training_outputs/params.json` |
| График потерь                          | `loss_plot.png` |
| Лог обучения                           | `training_log.json` |
| Описание обученной модели (model card) | `lora_weights/README.md` |


**Быстрая проверка** (использование готовых весов обученной модели):

```bash
python generate_after.py        # заново генерирует after_training_outputs/
python analyze_log.py           # формирует статистику лосса, сохраняет loss_plot.png
```

### Ссылки на ресурсы

- Датасет: https://huggingface.co/datasets/jxie/flickr8k
- Базовая модель: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
