"""проверка и очистка подписей датасета Flickr8k."""
import json
import os
import re
import unicodedata
from collections import Counter

from datasets import load_dataset

MIN_WORDS = 3
CAPTION_COLS = [f"caption_{i}" for i in range(5)]
OUT_PATH = "data/clean_captions.json"


def normalize_caption(text):
    """Нормализация подписи."""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([.,!?;:])", r"\1", t)
    t = re.sub(r"\s+'(s|re|ve|ll|d|m)\b", r"'\1", t)
    t = re.sub(r"\s+n't\b", "n't", t)
    t = re.sub(r"[\s.]+$", "", t)
    return t


def process_split(ds_split):
    caps_only = ds_split.remove_columns("image")
    stats = Counter()
    valid_indices, captions = [], {}

    for idx, row in enumerate(caps_only):
        seen, kept = set(), []
        for col in CAPTION_COLS:
            raw = row[col]
            stats["total"] += 1
            if raw is None or not str(raw).strip():
                stats["empty"] += 1
                continue
            if re.search(r"\s[.,!?;:]", str(raw)):
                stats["space_before_punct"] += 1
            clean = normalize_caption(raw)
            if len(clean.split()) < MIN_WORDS or not re.search(r"[a-z]", clean):
                stats["too_short"] += 1
                continue
            if clean in seen:
                stats["duplicate_in_image"] += 1
                continue
            seen.add(clean)
            kept.append(clean)

        stats["valid"] += len(kept)
        stats[f"images_with_{len(kept)}_valid_captions"] += 1
        if kept:
            valid_indices.append(idx)
            captions[str(idx)] = kept
        else:
            stats["images_without_valid"] += 1

    return valid_indices, captions, stats


def main():
    print("Загрузка Flickr8k...")
    ds = load_dataset("jxie/flickr8k")

    result = {"min_words": MIN_WORDS, "splits": {}}
    for split in ds:
        valid_indices, captions, st = process_split(ds[split])
        result["splits"][split] = {"valid_indices": valid_indices, "captions": captions}

        print(f"\n=== {split} ({len(ds[split])} изображений) ===")
        print(f"Всего подписей:                 {st['total']}")
        print(f"Пустых:                         {st['empty']}")
        print(f"Слишком коротких (<{MIN_WORDS} слов):    {st['too_short']}")
        print(f"Дубликатов внутри изображения:  {st['duplicate_in_image']}")
        print(f"С пробелом перед знаком:        {st['space_before_punct']}")
        print(f"Валидных подписей:              {st['valid']}")
        print(f"Валидных индексов изображений:  {len(valid_indices)}")
        print(f"Изображений без валидных подписей: {st['images_without_valid']}")
        dist = {k: v for k, v in sorted(st.items()) if k.startswith("images_with_")}
        print("Распределение числа валидных подписей на изображение:", dist)

    train_caps = result["splits"]["train"]["captions"]
    all_caps = [c for caps in train_caps.values() for c in caps]
    lens = [len(c.split()) for c in all_caps]
    print("\n=== Статистика train после очистки ===")
    print(f"Длина подписи (слов): min={min(lens)}, mean={sum(lens)/len(lens):.1f}, max={max(lens)}")
    cnt = Counter(all_caps)
    repeated = sum(1 for c, n in cnt.items() if n > 1)
    print(f"Подписей, повторяющихся у разных изображений: {repeated} (оставляем как есть)")

    ds_train = ds["train"].remove_columns("image")
    print("\n=== Примеры очистки ===")
    for i in range(3):
        for col in CAPTION_COLS[:2]:
            print(f"[{i}] до:    {ds_train[i][col]!r}")
        print(f"[{i}] после: {train_caps[str(i)][:2]}")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    print(f"\nСохранено: {OUT_PATH}")


if __name__ == "__main__":
    main()
