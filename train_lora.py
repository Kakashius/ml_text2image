"""дообучение Stable Diffusion 1.5 с LoRA на датасете Flickr8k."""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

import config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="/content/dataset")
    p.add_argument("--meta", default=None, help="по умолчанию <data_dir>/flickr8k_subset_metadata.json")
    p.add_argument("--max_steps", type=int, default=7500)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--ckpt_every", type=int, default=500, help="0 = не сохранять чекпоинты")
    p.add_argument("--output_dir", default="lora_weights")
    p.add_argument("--ckpt_path", default="lora_weights/checkpoints/last.pt")
    p.add_argument("--log_path", default="training_log.json")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--grad_checkpointing", action="store_true", help="экономит память GPU, но медленнее")
    p.add_argument("--no_resume", action="store_true")
    return p.parse_args()


class FlickrPairs(Dataset):
    """Читает пары img_XXXXX.jpg + img_XXXXX.txt."""

    def __init__(self, data_dir, ids, tokenizer):
        self.data_dir, self.ids, self.tokenizer = data_dir, ids, tokenizer
        self.tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        rid = self.ids[i]
        image = Image.open(f"{self.data_dir}/{rid}.jpg").convert("RGB")
        with open(f"{self.data_dir}/{rid}.txt", encoding="utf-8") as f:
            caption = f.read().strip()
        input_ids = self.tokenizer(
            caption, padding="max_length", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        ).input_ids[0]
        return {"pixel_values": self.tf(image), "input_ids": input_ids}


def save_json(path, obj):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "Нужен GPU (Runtime -> Change runtime type -> GPU)"
    device = "cuda"
    os.makedirs(args.output_dir, exist_ok=True)
    meta_path = args.meta or f"{args.data_dir}/flickr8k_subset_metadata.json"

    tokenizer = CLIPTokenizer.from_pretrained(config.MODEL_ID, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(config.MODEL_ID, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(config.MODEL_ID, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(config.MODEL_ID, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(config.MODEL_ID, subfolder="scheduler")
    assert noise_scheduler.config.prediction_type == "epsilon"

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    vae.to(device, dtype=torch.float16).eval()
    text_encoder.to(device, dtype=torch.float16).eval()
    unet.to(device, dtype=torch.float16)

    lora_config = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet.add_adapter(lora_config)
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    for p in lora_params:
        p.data = p.data.to(torch.float32)          # обучаемые параметры в fp32
    if args.grad_checkpointing:
        unet.enable_gradient_checkpointing()
    unet.train()

    n_train = sum(p.numel() for p in lora_params)
    n_total = sum(p.numel() for p in unet.parameters())
    assert all("lora" in n for n, p in unet.named_parameters() if p.requires_grad), "Обучаются не только LoRA!"
    assert not any(p.requires_grad for p in list(vae.parameters()) + list(text_encoder.parameters()))
    print(f"Обучаемых параметров (LoRA): {n_train/1e6:.2f} M из {n_total/1e6:.1f} M в UNet "
          f"({100*n_train/n_total:.2f}%)")

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    ids = [r["id"] for r in meta["records"] if r["split"] == "train"]
    dataset = FlickrPairs(args.data_dir, ids, tokenizer)
    print(f"Обучающих пар: {len(dataset)}; шагов в эпохе: {len(dataset)//args.batch_size}; "
          f"всего шагов: {args.max_steps}")

    def make_iter(seed):
        g = torch.Generator().manual_seed(seed)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                            num_workers=args.num_workers, generator=g, pin_memory=True)
        while True:
            for batch in loader:
                yield batch

    optimizer = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda")
    log, start_step = [], 0
    if args.ckpt_every > 0 and not args.no_resume and os.path.exists(args.ckpt_path):
        ck = torch.load(args.ckpt_path, map_location="cpu")
        set_peft_model_state_dict(unet, ck["lora"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        log, start_step = ck["log"], ck["step"]
        print(f"Возобновление с шага {start_step}")

    def save_ckpt(next_step):
        d = os.path.dirname(args.ckpt_path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = args.ckpt_path + ".tmp"
        torch.save({"step": next_step, "lora": get_peft_model_state_dict(unet),
                    "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "log": log}, tmp)
        os.replace(tmp, args.ckpt_path)
        save_json(args.log_path, log)

    torch.manual_seed(config.SEED + start_step)
    data_iter = make_iter(config.SEED + start_step)
    t0 = time.time()
    pbar = tqdm(range(start_step, args.max_steps + 1), initial=start_step, total=args.max_steps + 1)
    for step in pbar:
        batch = next(data_iter)
        pixel_values = batch["pixel_values"].to(device, dtype=torch.float16, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        update = step < args.max_steps

        with torch.no_grad():
            latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
            encoder_hidden_states = text_encoder(input_ids)[0]
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                      (latents.shape[0],), device=device).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

        with torch.set_grad_enabled(update):
            with torch.autocast("cuda", dtype=torch.float16):
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
            loss = F.mse_loss(model_pred.float(), noise.float())

        if update:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            scaler.step(optimizer)
            scaler.update()

        if step % args.log_every == 0:
            val = loss.item()
            assert math.isfinite(val), f"Лосс не конечен на шаге {step}"
            log.append({"step": step, "loss": round(val, 6)})
            pbar.set_postfix(loss=f"{val:.4f}")

        if update and args.ckpt_every > 0 and (step + 1) % args.ckpt_every == 0:
            save_ckpt(step + 1)

    # Сохранение результатов
    save_json(args.log_path, log)
    unet_lora_state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(
        save_directory=args.output_dir, unet_lora_layers=unet_lora_state, safe_serialization=True)

    print(f"\nГотово за {(time.time() - t0)/60:.1f} мин. Пик памяти GPU: "
          f"{torch.cuda.max_memory_allocated()/1e9:.1f} ГБ")
    print(f"Веса:  {args.output_dir}/pytorch_lora_weights.safetensors")
    print(f"Лог:   {args.log_path} ({len(log)} записей)")


if __name__ == "__main__":
    main()
