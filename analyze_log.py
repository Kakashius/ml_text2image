"""анализ training_log.json."""
import argparse
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default="training_log.json")
    p.add_argument("--out", default="loss_plot.png")
    p.add_argument("--spike", type=float, default=0.5, help="порог всплеска")
    p.add_argument("--window", type=int, default=5, help="окно скользящего среднего (в записях)")
    p.add_argument("--block", type=int, default=1500, help="размер блока шагов для средних")
    return p.parse_args()


def moving_average(values, w):
    half = w // 2
    return [statistics.mean(values[max(0, i - half): i + half + 1]) for i in range(len(values))]


def main():
    args = parse_args()
    with open(args.log, encoding="utf-8") as f:
        log = json.load(f)
    steps = [r["step"] for r in log]
    losses = [r["loss"] for r in log]
    assert steps == sorted(steps) and steps[0] == 0, "Некорректный порядок шагов в логе"

    n = len(log)
    i_min = min(range(n), key=losses.__getitem__)
    i_max = max(range(n), key=losses.__getitem__)
    spikes = [(s, l) for s, l in zip(steps, losses) if l > args.spike]

    print(f"Записей в логе: {n} (шаги {steps[0]}..{steps[-1]}, шаг {steps[1]-steps[0]})\n")
    print(f"Начальное значение (шаг 0):   {losses[0]:.4f}")
    print(f"Финальное значение (шаг {steps[-1]}): {losses[-1]:.4f}")
    print(f"Минимум:                      {losses[i_min]:.4f} (шаг {steps[i_min]})")
    print(f"Максимум:                     {losses[i_max]:.4f} (шаг {steps[i_max]})")
    print(f"Среднее / медиана:            {statistics.mean(losses):.4f} / {statistics.median(losses):.4f}")

    print("\n5 наименьших значений:")
    for i in sorted(range(n), key=losses.__getitem__)[:5]:
        print(f"  шаг {steps[i]:>5d}: {losses[i]:.4f}")

    print(f"\nВсплески (лосс > {args.spike}): {len(spikes)}")
    for s, l in spikes:
        print(f"  шаг {s:>5d}: {l:.4f}")

    n_blocks = (steps[-1] + args.block - 1) // args.block
    print(f"\nСтатистика по блокам по {args.block} шагов (лосс отдельных батчей):")
    print(f"{'Шаги':>12s}{'записей':>9s}{'среднее':>10s}{'медиана':>10s}{'мин':>9s}{'макс':>9s}")
    for b in range(n_blocks):
        lo, hi = b * args.block, (b + 1) * args.block
        vals = [l for s, l in zip(steps, losses)
                if lo <= s < hi or (b == n_blocks - 1 and s == hi)]
        if vals:
            print(f"{lo:>6d}-{hi:<5d}{len(vals):>9d}{statistics.mean(vals):>10.4f}"
                  f"{statistics.median(vals):>10.4f}{min(vals):>9.4f}{max(vals):>9.4f}")

    marks = {steps[0]: "старт", steps[-1]: "финал", steps[i_min]: "минимум"}
    for s, _ in spikes:
        marks.setdefault(s, "всплеск")
    sample_steps = {0, 100, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, steps[-1]} & set(steps)
    shown = sorted(sample_steps | set(marks))
    loss_by_step = dict(zip(steps, losses))
    print("\nТаблица «шаг - лосс» (примеры значений):")
    print(f"{'Step':>7s}{'Loss':>10s}  Примечание")
    for s in shown:
        print(f"{s:>7d}{loss_by_step[s]:>10.4f}  {marks.get(s, '')}")

    ma = moving_average(losses, args.window)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(steps, losses, "o-", color="tab:blue", alpha=0.45, markersize=4, linewidth=1,
            label="лосс текущего батча (каждые 100 шагов)")
    ax.plot(steps, ma, color="tab:red", linewidth=2.5, label=f"скользящее среднее ({args.window} записей)")
    ax.axhline(args.spike, color="gray", linestyle="--", linewidth=1, label=f"порог всплеска ({args.spike})")
    ax.annotate(f"минимум {losses[i_min]:.4f}", (steps[i_min], losses[i_min]),
                xytext=(10, 25), textcoords="offset points", arrowprops=dict(arrowstyle="->"))
    ax.annotate(f"финал {losses[-1]:.4f}", (steps[-1], losses[-1]),
                xytext=(-85, 35), textcoords="offset points", arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("Шаг обучения")
    ax.set_ylabel("MSE (предсказание шума)")
    ax.set_title("Лосс при дообучении LoRA (Stable Diffusion 1.5, Flickr8k)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"\nГрафик сохранён: {args.out}")


if __name__ == "__main__":
    main()
