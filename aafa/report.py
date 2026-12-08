"""Lock the default on validation only. Test and cross-singer reports are descriptive."""

import json
from collections import defaultdict
import numpy as np
from .dataset import OUT, dump


def load(split, method):
    return json.loads(
        (OUT / "reports" / f"{split}-{method}.json").read_text(encoding="utf8")
    )


def select():
    c = load("valid", "cvec")
    t = load("valid", "tifa")
    conditions = ("orig", "p5")
    for cond in conditions:
        if set(c["metrics"][cond]["by_song"]) != set(t["metrics"][cond]["by_song"]):
            raise ValueError("Unequal evaluation songs")
    c_ids = {(r["pair"], r["condition"], r["n"]) for r in c["per_pair"]}
    t_ids = {(r["pair"], r["condition"], r["n"]) for r in t["per_pair"]}
    assert c_ids == t_ids

    def val(d, k):
        return sum(d["metrics"][v]["song_macro"][k] for v in conditions) / len(
            conditions
        )

    scores = {
        d["method"]: {k: val(d, k) for k in ("mae_ms", "p90_ms", "coverage")}
        for d in (c, t)
    }
    ct, tt = scores["cvec"], scores["tifa"]
    win = (
        tt["mae_ms"] < ct["mae_ms"]
        and tt["p90_ms"] <= ct["p90_ms"]
        and tt["coverage"] >= ct["coverage"] - 1e-8
    )
    cm = {(r["pair"], r["condition"]): r for r in c["per_pair"]}
    fails = []
    for r in t["per_pair"]:
        base = cm[r["pair"], r["condition"]]
        if r["mae_ms"] is not None and base["mae_ms"] is not None:
            fails.append(
                dict(
                    pair=r["pair"],
                    song=r["song"],
                    condition=r["condition"],
                    style_a=r["a_style"],
                    style_b=r["b_style"],
                    extra_mae_ms=r["mae_ms"] - base["mae_ms"],
                )
            )
    groups = defaultdict(list)
    for r in fails:
        groups[
            r["condition"] + " / " + " + ".join(sorted((r["style_a"], r["style_b"])))
        ].append(r["extra_mae_ms"])
    worst = sorted(
        (
            dict(group=k, pairs=len(v), extra_mae_ms=float(np.mean(v)))
            for k, v in groups.items()
            if len(v) >= 3
        ),
        key=lambda r: -r["extra_mae_ms"],
    )
    result = {
        "default": "tifa" if win else "cvec",
        "rule": "Validation only; equal weight per song and original/+5 condition. Strictly lower MAE, non-increasing P90, no loss of coverage. Synthetic and held-out tests excluded.",
        "scores": scores,
        "largest_tifa_regressions": sorted(fails, key=lambda r: -r["extra_mae_ms"])[
            :12
        ],
        "style_deltas": worst,
    }
    dump(OUT / "selection.json", result)
    print("selected", result["default"], scores, flush=True)


def render():
    decision = json.loads((OUT / "selection.json").read_text(encoding="utf8"))
    ds = json.loads((OUT / "dataset.json").read_text(encoding="utf8"))
    lines = [
        "# AAFA 句级干声对齐：第一轮结果",
        "",
        f"默认方法：**{decision['default']}**（仅依据验证集选型，未用测试集调参）。",
        "",
        f"样本对：{ds['pairs']}。真实标注参考全部来自 TIFA，不使用 GTSinger 边界。",
        "",
        "MAE 与 P90 的单位是毫秒。各曲目先汇总边界，再对曲目等权平均。命中率以全部锚点为分母；无映射也算未命中。",
        "",
        "| 集合 | 方法 | 条件 | 对数 | 曲数 | MAE | P90 | ≤50 ms | 覆盖率 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("valid", "test", "cross"):
        for method in ("mel", "cvec", "tifa"):
            if not (OUT / "reports" / f"{split}-{method}.json").is_file():
                continue
            for v, d in load(split, method)["metrics"].items():
                s = d["song_macro"]
                lines.append(
                    f"| {split} | {method} | {v} | {d['pairs']} | {d['songs']} | {s['mae_ms']:.1f} | {s['p90_ms']:.1f} | {s['hit50']:.1%} | {s['coverage']:.1%} |"
                )
    lines += [
        "",
        "**条件。** `orig` 和 `p5` 衡量与 TIFA 教师的一致性。`p5` 只移调 B 而不改变它的采样点数；`known_warp` 使用与真实复唱不同的单录音变速对和预设折线映射，不依赖教师边界。相位声码器会引入小的瞬态误差。",
        "",
        "**范围。** `cross` 只有《Heartful Song》一首。配对取两段录音中可唯一匹配的共同短句，多个样本会复用录音。输入是预先切好的同词干声，不是整曲检索、漏唱检测或混音对齐。",
        "",
        "**TIFA 适配器相对 ContentVec 的验证集差异。** 下表是同条件、同录音对的平均 MAE 差值（正数表示 TIFA 较差），每组至少 3 对。",
        "",
        "| 条件 / 唱法 | 对数 | TIFA − cvec (ms) |",
        "|---|---:|---:|",
    ]
    for r in decision["style_deltas"][:6]:
        lines.append(f"| {r['group']} | {r['pairs']} | {r['extra_mae_ms']:+.1f} |")
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    render()
