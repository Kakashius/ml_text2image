"""сохранение метаданных подвыборки."""
import json
import os
from collections import Counter

CLEAN_PATH = "data/clean_captions.json"
PAIRS_PATH = "data/selected_pairs.json"
OUT_PATH = "flickr8k_subset_metadata.json"


def main():
    with open(CLEAN_PATH, encoding="utf-8") as f:
        clean = json.load(f)
    with open(PAIRS_PATH, encoding="utf-8") as f:
        sel = json.load(f)

    captions = clean["splits"]["train"]["captions"]

    records = []
    for pos, p in enumerate(sel["pairs"], start=1):
        img_idx, cap_idx = p["image_idx"], p["caption_idx"]
        records.append({
            "id": f"img_{pos:05d}",
            "image_idx": img_idx,
            "caption_idx": cap_idx,
            "caption": captions[str(img_idx)][cap_idx],
            "source_split": "train",
            "split": "train" if p["train"] else "reserve",
        })

    assert len(records) == sel["n_selected"], "Число записей не совпадает"
    assert len({r["id"] for r in records}) == len(records), "Повторяющиеся id"
    assert len({(r["image_idx"], r["caption_idx"]) for r in records}) == len(records), "Повторяющиеся пары"
    assert all(r["caption"].strip() for r in records), "Пустая подпись"
    n_train = sum(r["split"] == "train" for r in records)
    assert n_train == sel["n_train"], "Число обучающих записей не совпадает"
    assert all(r["split"] == "train" for r in records[:n_train]), "Нарушен порядок: первые записи должны быть train"

    meta = {
        "dataset": "jxie/flickr8k",
        "seed": sel["seed"],
        "n_records": len(records),
        "n_train": n_train,
        "n_reserve": len(records) - n_train,
        "records": records,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    size_mb = os.path.getsize(OUT_PATH) / 1e6
    split_cnt = Counter(r["split"] for r in records)
    print(f"Записей всего:        {len(records)}")
    print(f"  train:              {split_cnt['train']}")
    print(f"  reserve:            {split_cnt['reserve']}")
    print(f"Размер файла:         {size_mb:.1f} МБ")
    print(f"Уникальных изображений: {len({r['image_idx'] for r in records})}")
    print("\nПример записей:")
    print(json.dumps(records[:3], ensure_ascii=False, indent=2))
    print(f"\nСохранено: {OUT_PATH}")


if __name__ == "__main__":
    main()
