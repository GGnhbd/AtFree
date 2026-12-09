#!/usr/bin/env python3
import argparse, json, math
from pathlib import Path
import matplotlib.pyplot as plt


def load_objs(p):
    s = Path(p).read_text(encoding="utf-8").strip(); dec = json.JSONDecoder(); i = 0; out = []
    while i < len(s):
        while i < len(s) and s[i].isspace(): i += 1
        if i >= len(s): break
        obj, j = dec.raw_decode(s, i); out.append(obj); i = j
    return out


def f(x, d=0.0):
    try:
        v = float(x)
        return d if math.isnan(v) or math.isinf(v) else v
    except Exception:
        return d


def extract(objs):
    full = stage1 = None; s2 = []
    for o in objs:
        mode = (o.get("modes") or [""])[0]
        if mode == "full":
            full = {"name":"Full","b":None,"m":o["full"]}
        elif mode == "stage1_only":
            stage1 = {"name":"Stage1","b":o.get("stage1_keep_ratio", None),"m":o["stage1_only"]}
        elif mode == "stage1_then_stage2_span":
            b = f(o.get("stage2_span_budget_scale"))
            s2.append({"name":f"Stage2 B={b:.2f}","b":b,"m":o["stage1_then_stage2_span"]})
    if full is None or stage1 is None or not s2:
        raise RuntimeError("Need full, stage1, and stage2 sweep records in summary.")
    byb = {round(x["b"], 6): x for x in s2}
    return full, stage1, [byb[k] for k in sorted(byb)]


def metric(r, k): return f(r["m"].get(k))


def setup():
    plt.rcParams.update({
        "font.family":"serif", "font.serif":["Times New Roman","Times","DejaVu Serif"],
        "font.size":10.5, "axes.labelsize":10.5, "axes.titlesize":11.2,
        "legend.fontsize":8.8, "xtick.labelsize":9, "ytick.labelsize":9,
        "axes.spines.top":False, "axes.spines.right":False,
        "axes.grid":True, "grid.alpha":0.20, "grid.linewidth":0.55,
        "pdf.fonttype":42, "ps.fonttype":42,
    })


def annotate_budgets(ax, xs, ys, bs):
    keep = {0.25, 0.35, 0.50, 0.85, 1.00}
    for x, y, b in zip(xs, ys, bs):
        if round(b, 2) in keep:
            offset = (4, -6) if round(b, 2) == 0.25 else (4, 4)
            ax.annotate(f"{b:.2g}", (x, y), xytext=offset, textcoords="offset points", fontsize=8, color="#4C78A8")


def point(ax, x, y, marker, color, label, size=62):
    ax.scatter([x], [y], s=size, marker=marker, facecolor=color, edgecolor="white", linewidth=0.8, zorder=6, label=label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="eval/summary.json")
    ap.add_argument("--out_dir", default="results/figures/stage2_sweep")
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    full, st1, s2 = extract(load_objs(a.summary)); setup()

    fp, ft, fm = metric(full,"avg_prompt_tokens"), metric(full,"avg_ttft_s"), metric(full,"avg_peak_gpu_mem_mb")
    bs = [r["b"] for r in s2]
    x = [metric(r,"avg_prompt_tokens") / fp * 100 for r in s2]
    f1 = [metric(r,"token_f1") for r in s2]
    ttft_speed = [ft / metric(r,"avg_ttft_s") for r in s2]
    mem = [metric(r,"avg_peak_gpu_mem_mb") / 1024 for r in s2]
    best_i = max(range(len(s2)), key=lambda i: f1[i])

    full_x, st1_x = 100.0, metric(st1,"avg_prompt_tokens") / fp * 100
    full_f1, st1_f1 = metric(full,"token_f1"), metric(st1,"token_f1")
    full_speed, st1_speed = 1.0, ft / metric(st1,"avg_ttft_s")

    c_stage2 = "#7AA6C2"   # soft blue
    c_stage2_dark = "#4C78A8"
    c_full = "#8C8C8C"     # muted gray
    c_stage1 = "#D98C72"   # muted salmon
    c_best = "#E6A23C"     # soft amber
    c_speed = "#74A57F"    # soft green

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)

    ax = axes[0]
    ax.plot(x, f1, "o-", lw=2.0, ms=5.0, color=c_stage2, markerfacecolor="white", markeredgecolor=c_stage2_dark, label="Stage2 budget sweep")
    point(ax, full_x, full_f1, "s", c_full, "Full", 70)
    point(ax, st1_x, st1_f1, "^", c_stage1, "Stage1 top-0.85", 76)
    ax.scatter([x[best_i]], [f1[best_i]], s=130, facecolor="none", edgecolor=c_best, linewidth=2.0, zorder=7, label=f"Best Stage2 (B={bs[best_i]:.2g})")
    annotate_budgets(ax, x, f1, bs)
    ax.set_xlabel("Prompt length relative to full (%)")
    ax.set_ylabel("Token F1")
    ax.set_title("Answer quality vs. compression")
    ax.legend(loc="best", frameon=True, framealpha=0.92, borderpad=0.35, handlelength=1.6)

    ax = axes[1]
    ax.plot(x, ttft_speed, "D-", lw=2.0, ms=4.6, color=c_speed, markerfacecolor="white", markeredgecolor="#4F7F5D", label="Stage2 budget sweep")
    point(ax, full_x, full_speed, "s", c_full, "Full", 70)
    point(ax, st1_x, st1_speed, "^", c_stage1, "Stage1 top-0.85", 76)
    ax.scatter([x[best_i]], [ttft_speed[best_i]], s=130, facecolor="none", edgecolor=c_best, linewidth=2.0, zorder=7, label=f"Best F1 Stage2 (B={bs[best_i]:.2g})")
    annotate_budgets(ax, x, ttft_speed, bs)
    ax.axhline(1.0, ls="--", lw=1.0, color=c_full, alpha=0.65)
    ax.set_xlabel("Prompt length relative to full (%)")
    ax.set_ylabel("TTFT speedup vs. full (×)")
    ax.set_title("Latency gain vs. compression")
    ax.legend(loc="best", frameon=True, framealpha=0.92, borderpad=0.35, handlelength=1.6)

    fig.suptitle("Stage2 Span Policy Improves the Quality--Latency Trade-off", y=1.1)
    fig.savefig(out/"stage2_sweep_main.pdf", bbox_inches="tight")
    fig.savefig(out/"stage2_sweep_main.png", dpi=300, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(4.9, 3.25), constrained_layout=True)
    sc = ax.scatter(x, f1, c=ttft_speed, s=76, cmap="YlGnBu", edgecolor="white", lw=0.7, zorder=3)
    ax.plot(x, f1, color=c_stage2, alpha=.45, lw=1.2)
    point(ax, full_x, full_f1, "s", c_full, "Full", 70)
    point(ax, st1_x, st1_f1, "^", c_stage1, "Stage1", 76)
    ax.scatter([x[best_i]], [f1[best_i]], s=135, facecolor="none", edgecolor=c_best, lw=2.0, zorder=7)
    for xx, yy, b in zip(x, f1, bs):
        offset = (4, -10) if round(b, 2) == 0.25 else (4, 4)
        ax.annotate(f"{b:.2g}", (xx, yy), xytext=offset, textcoords="offset points", fontsize=8, color="#4C78A8")
    ax.set_xlabel("Prompt length relative to full (%)")
    ax.set_ylabel("Token F1")
    ax.set_title("Pareto view")
    cb = fig.colorbar(sc, ax=ax, pad=.02); cb.set_label("TTFT speedup vs. full (×)")
    ax.legend(frameon=True, framealpha=0.92, borderpad=0.35)
    fig.savefig(out/"stage2_sweep_pareto.pdf", bbox_inches="tight")
    fig.savefig(out/"stage2_sweep_pareto.png", dpi=300, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(4.9, 3.25), constrained_layout=True)
    sc = ax.scatter(ttft_speed, f1, c=x, s=78, cmap="Blues_r", edgecolor="white", lw=0.75, zorder=3)
    ax.plot(ttft_speed, f1, color=c_stage2, alpha=.45, lw=1.25)
    point(ax, full_speed, full_f1, "s", c_full, "Full", 72)
    point(ax, st1_speed, st1_f1, "^", c_stage1, "Stage1", 78)
    ax.scatter([ttft_speed[best_i]], [f1[best_i]], s=140, facecolor="none", edgecolor=c_best, lw=2.0, zorder=7, label=f"Best Stage2 (B={bs[best_i]:.2g})")
    for xx, yy, b in zip(ttft_speed, f1, bs):
        if round(b, 2) in {0.25, 0.35, 0.50, 0.85, 1.00}:
            offset = (4, -10) if round(b, 2) == 0.25 else (4, 4)
            ax.annotate(f"{b:.2g}", (xx, yy), xytext=offset, textcoords="offset points", fontsize=8, color="#4C78A8")
    ax.set_xlabel("TTFT speedup vs. full (×)")
    ax.set_ylabel("Token F1")
    ax.set_title("F1--TTFT trade-off")
    cb = fig.colorbar(sc, ax=ax, pad=.02); cb.set_label("Prompt length relative to full (%)")
    ax.legend(frameon=True, framealpha=0.92, borderpad=0.35)
    fig.savefig(out/"stage2_sweep_f1_ttft_tradeoff.pdf", bbox_inches="tight")
    fig.savefig(out/"stage2_sweep_f1_ttft_tradeoff.png", dpi=300, bbox_inches="tight")

    with open(out/"stage2_sweep_table.tsv", "w", encoding="utf-8") as w:
        w.write("method\tbudget\ttoken_f1\tdelta_f1_vs_full\tavg_prompt_tokens\tprompt_token_reduction_pct\tavg_ttft_s\tttft_speedup_vs_full\n")
        for r in [full, st1] + s2:
            if r["name"] == "Full":
                b = "NA"
            elif r["name"] == "Stage1":
                b = "NA" if r["b"] is None else f"{float(r['b']):.2f}"
            else:
                b = f"{float(r['b']):.2f}"
            cur_f1 = metric(r, "token_f1")
            prompt_tokens = metric(r, "avg_prompt_tokens")
            prompt_pct = 100.0 * prompt_tokens / fp
            ttft = metric(r, "avg_ttft_s")
            w.write(
                f"{r['name']}\t{b}\t{cur_f1:.6f}\t{cur_f1 - full_f1:.6f}\t"
                f"{prompt_tokens:.2f}\t{100.0 - prompt_pct:.2f}\t"
                f"{ttft:.6f}\t{ft/ttft:.6f}\n"
            )

    print(f"Best Stage2 B={bs[best_i]:.2f}: F1={f1[best_i]:.4f}, TTFT speedup={ttft_speed[best_i]:.2f}x, mem={mem[best_i]:.2f}GiB")
    print(f"Saved figures/table to {out}")

if __name__ == "__main__":
    main()
