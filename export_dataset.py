"""экспорт изображений и подписей."""
import json
import os
import random
import zipfile
from collections import defaultdict

from datasets import load_dataset
from PIL import Image, ImageOps
from tqdm import tqdm

META_PATH = "flickr8k_subset_metadata.json"
OUT_DIR = "/content/export_dataset"      # локальный диск Colab
ZIP_PATH = "data/dataset.zip"            # итоговый архив датасета
SIZE = 512
JPEG_QUALITY = 90


def prepare_image(img):
    img = img.convert("RGB")
    return ImageOps.fit(img, (SIZE, SIZE), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def main():
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    records = meta["records"]
    os.makedirs(OUT_DIR, exist_ok=True)

    by_image = defaultdict(list)
    for r in records:
        by_image[r["image_idx"]].append(r)

    ds_train = load_dataset("jxie/flickr8k", split="train")

    written = skipped = upscaled = 0
    min_w = min_h = 10**9
    for image_idx in tqdm(sorted(by_image), desc="Экспорт"):
        todo = [r for r in by_image[image_idx]
                if not os.path.exists(f"{OUT_DIR}/{r['id']}.txt")]
        skipped += len(by_image[image_idx]) - len(todo)
        if not todo:
            continue

        img = ds_train[image_idx]["image"]
        w, h = img.size
        min_w, min_h = min(min_w, w), min(min_h, h)
        if min(w, h) < SIZE:
            upscaled += 1
        prepared = prepare_image(img)

        for r in todo:
            prepared.save(f"{OUT_DIR}/{r['id']}.jpg", "JPEG", quality=JPEG_QUALITY)
            with open(f"{OUT_DIR}/{r['id']}.txt", "w", encoding="utf-8") as f:
                f.write(r["caption"])
            written += 1

    print(f"\nЗаписано новых записей: {written}, пропущено (уже были): {skipped}")
    print(f"Изображений с короткой стороной < {SIZE}px (увеличены): {upscaled}")

    # Проверка целостности
    files = os.listdir(OUT_DIR)
    n_jpg = sum(f.endswith(".jpg") for f in files)
    n_txt = sum(f.endswith(".txt") for f in files)
    print(f"\nФайлов .jpg: {n_jpg}, файлов .txt: {n_txt}, записей в метаданных: {len(records)}")
    assert n_jpg == n_txt == len(records), "Число файлов не совпадает с числом записей"

    for r in random.Random(0).sample(records, 200):
        with Image.open(f"{OUT_DIR}/{r['id']}.jpg") as im:
            assert im.size == (SIZE, SIZE) and im.mode == "RGB", f"{r['id']}: неверный формат"
        with open(f"{OUT_DIR}/{r['id']}.txt", encoding="utf-8") as f:
            assert f.read() == r["caption"], f"{r['id']}: подпись не совпадает"
    print("Выборочная проверка 200 записей пройдена (512x512, RGB, подписи совпадают)")

    os.makedirs(os.path.dirname(ZIP_PATH), exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_STORED) as zf:
        for r in tqdm(records, desc="ZIP"):
            for ext in ("jpg", "txt"):
                zf.write(f"{OUT_DIR}/{r['id']}.{ext}", arcname=f"{r['id']}.{ext}")
        zf.write(META_PATH, arcname=META_PATH)
    print(f"\nАрхив: {ZIP_PATH}, размер {os.path.getsize(ZIP_PATH) / 1e9:.2f} ГБ")


if __name__ == "__main__":
    main()
