"""формирование пар (изображение, подпись) и выбор подвыборки."""
import json
import random
from collections import Counter

SEED = 42            # seed для генерации картинок
N_SELECTED = 20000   # размер отобранной подвыборки
N_TRAIN = 15000      # сколько пар пойдёт в обучение
IN_PATH = "data/clean_captions.json"
OUT_PATH = "data/selected_pairs.json"


def build_pairs(train_part):
    pairs = []
    for img_idx in train_part["valid_indices"]:
        for cap_idx in range(len(train_part["captions"][str(img_idx)])):
            pairs.append((img_idx, cap_idx))
    return pairs


def select_pairs(pairs, seed, n):
    rng = random.Random(seed)
    shuffled = pairs.copy()
    rng.shuffle(shuffled)
    return shuffled[:n]


def main():
    with open(IN_PATH, encoding="utf-8") as f:
        clean = json.load(f)
    train_part = clean["splits"]["train"]
    captions = train_part["captions"]

    pairs = build_pairs(train_part)
    n_images = len(train_part["valid_indices"])
    print(f"Изображений в train:                    {n_images}")
    print(f"Всего пар (изображение, подпись):       {len(pairs)}")
    assert len(pairs) >= N_SELECTED, "Валидных пар меньше, чем нужно отобрать"

    selected = select_pairs(pairs, SEED, N_SELECTED)
    assert selected == select_pairs(pairs, SEED, N_SELECTED), "Отбор не воспроизводим"
    assert len(set(selected)) == N_SELECTED, "В выборке есть повторяющиеся пары"
    train_pairs = selected[:N_TRAIN]

    uniq_sel = len({i for i, _ in selected})
    uniq_train = len({i for i, _ in train_pairs})
    print(f"\nSeed:                                   {SEED}")
    print(f"Отобрано пар:                           {len(selected)}")
    print(f"  из них в обучение:                    {len(train_pairs)}")
    print(f"Уникальных изображений в отобранных:    {uniq_sel} из {n_images}")
    print(f"Уникальных изображений в обучении:      {uniq_train} из {n_images}")

    per_image = Counter(Counter(i for i, _ in train_pairs).values())
    print("Сколько подписей приходится на изображение в обучающих парах:")
    for k in sorted(per_image):
        print(f"  {k} подп.: {per_image[k]} изображений")

    print("\nПримеры отобранных пар:")
    for img_idx, cap_idx in selected[:5]:
        print(f"  image_idx={img_idx:<5d} caption_idx={cap_idx}: {captions[str(img_idx)][cap_idx]}")

    out = {
        "seed": SEED,
        "n_selected": N_SELECTED,
        "n_train": N_TRAIN,
        "pairs": [
            {"image_idx": i, "caption_idx": c, "train": pos < N_TRAIN}
            for pos, (i, c) in enumerate(selected)
        ],
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"\nСохранено: {OUT_PATH}")


if __name__ == "__main__":
    main()
