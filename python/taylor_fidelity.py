#!/usr/bin/env python
"""
Taylor Attention 근사 충실도 분석 (분석 A + B) 과 발표/포스터용 그림.
python 폴더에 두고 실행한다 (--weights/--data 를 쓸 때는 taylor_golden.py 가 같은 폴더에 있어야 한다).

[무엇을 그리나]
  Taylor Attention 은 softmax 의 한 행을  a_ij ≈ 1/4 * (1 + δ_ij)  로 바꾼다.
  δ_ij = (softmax 로짓의 행 평균 대비 편차).  학습된 γ 를 쓰는 우리 구조에서는 δ = 4γ(s - s̄)  (RTL 정수 모델에서는 δ = 4(s - mean)/256).
  그림 1 (fidelity)  : 데이터 없이 수학만으로 그린 근사 충실도
     (a) 한 원소의 가중치: softmax vs Taylor, 편차 δ 에 따라   -> 안전 범위(오차 <= tol) 표시
     (b) 로짓이 N(0, σ²) 인 행에서 두 가중치 행의 거리(TV, 1/2 Σ|a_softmax - a_taylor|), σ 를 키우며
     (c) 같은 σ 에서 음수 가중치가 생기는 행의 비율, 최대 가중치 위치(top-1)가 softmax 와 같은 비율
  그림 2 (measured)  : --weights, --data 를 주면 Test 윈도우에서 실제 δ 분포(정상 vs 이상)를 안전 범위와 겹쳐 그린다.

[실행 예]  (python 폴더에서)
  python taylor_fidelity.py --size poster --out fidelity_poster
  python taylor_fidelity.py --size slide  --out fidelity_slide
  python taylor_fidelity.py --size poster --out fidelity_poster --weights final_taylor\\model_taylor_fp32.npz --data dataset_t_hard
  (영문 라벨: --lang en)

[출력] fig_a_curve / fig_b_error / fig_c_negative (.png/.svg), fig_measured.png/.svg(측정 시), fidelity_numbers.json, fidelity_curve.csv, measured_stats.json(측정 시)

[주의] 이 스크립트는 서버에서 실행해 보지 않았다. 글꼴/레이아웃은 PC 에서 그림을 보고 확인할 것.
       한글 글꼴은 Malgun Gothic(Windows) -> NanumGothic -> AppleGothic 순으로 찾는다.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# 색맹 안전 (Okabe-Ito): softmax = 파랑(비교 대상), Taylor = 주황(초점)
C_SOFT = "#0072B2"
C_TAYLOR = "#D55E00"
C_GREY = "#6E6E6E"
C_BAND = "#E4E4E4"
C_NORMAL = "#0072B2"
C_ANOM = "#D55E00"

# 글자 크기 (제목/축 라벨, 범례/주석, 눈금) 와 선 굵기, 그림 크기(인치)
PRESETS = {
    "poster": dict(figsize=(18.0, 7.2), sizes=(30, 26, 24), lw=4.0, ms=9, fig2=(10.5, 7.2)),
    "slide": dict(figsize=(13.33, 5.2), sizes=(22, 19, 18), lw=3.2, ms=7, fig2=(8.5, 5.4)),
    "paper": dict(figsize=(7.2, 2.7), sizes=(9, 8, 7), lw=1.6, ms=3.5, fig2=(3.5, 2.7)),
}

TEXT = {
    "ko": dict(
        title_a="작은 편차에서는 softmax와 겹친다",
        title_b="편차가 클수록 근사 오차가 커진다",
        title_c="큰 편차에서는 음수 가중치가 생긴다",
        xa="점수 편차 δ (행 평균 대비)",
        ya="원소 가중치",
        xb="로짓 편차의 크기 σ",
        yb="softmax와의 거리 (TV)",
        yc="행의 비율",
        soft="softmax", taylor="Taylor Attention",
        safe="오차 ≤ {tol:g} 범위",
        neg="Taylor 가중치 < 0",
        mean="평균", p99="99번째 백분위",
        neg_rows="음수 가중치 행",
        top1="최대 가중치 위치가 softmax와 같은 행",
        title_m="실제 입력의 편차는 유효 범위 안에 있다",
        xm="편차 크기 |δ|",
        ym="누적 비율 (|δ| 이하)",
        normal="정상 윈도우", anom="이상 윈도우",
        safe_m="안전 범위 한계",
    ),
    "en": dict(
        title_a="Overlaps softmax at small deviations",
        title_b="Approximation error grows with deviation",
        title_c="Large deviations produce negative weights",
        xa="Deviation δ (from row mean)",
        ya="Element weight",
        xb="Logit spread σ",
        yb="Distance to softmax (TV)",
        yc="Fraction of rows",
        soft="softmax", taylor="Taylor Attention",
        safe="error ≤ {tol:g} range",
        neg="Taylor weight < 0",
        mean="mean", p99="99th percentile",
        neg_rows="rows w/ negative weight",
        top1="rows whose top-1 matches softmax",
        title_m="Real input deviations stay inside the valid range",
        xm="Deviation magnitude |δ|",
        ym="Cumulative fraction",
        normal="normal windows", anom="anomalous windows",
        safe_m="safe-range limit",
    ),
}


def set_style(size_key):
    p = PRESETS[size_key]
    base, small, tick = p["sizes"]
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": base,
        "axes.labelsize": base, "axes.titlesize": base, "axes.titleweight": "regular",
        "axes.titlelocation": "left",
        "xtick.labelsize": tick, "ytick.labelsize": tick,
        "legend.fontsize": small, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.linewidth": max(1.0, p["lw"] / 3.0),
        "xtick.major.width": max(1.0, p["lw"] / 3.0), "ytick.major.width": max(1.0, p["lw"] / 3.0),
        "svg.fonttype": "path", "pdf.fonttype": 42,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    return p


# ---------------------------------------------------------------------------
# 수학
# ---------------------------------------------------------------------------
def softmax_rows(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def taylor_rows(z):
    """1/4 (1 + (z - 행평균))"""
    return 0.25 * (1.0 + z - z.mean(axis=-1, keepdims=True))


def element_curve(x):
    """행 [x, -x/3, -x/3, -x/3] (평균 0) 에서 첫 원소의 가중치"""
    z = np.stack([x, -x / 3, -x / 3, -x / 3], axis=-1)
    return softmax_rows(z)[:, 0], taylor_rows(z)[:, 0]


def safe_interval(x, a_soft, a_tay, tol):
    """0 에서 양쪽으로 가며 |오차| 가 처음 tol 을 넘는 지점"""
    err = np.abs(a_soft - a_tay)
    pos = x >= 0
    neg = x <= 0
    xp = x[pos][np.argmax(err[pos] > tol)] if np.any(err[pos] > tol) else x[pos][-1]
    xn_arr = x[neg][::-1]
    en = err[neg][::-1]
    xn = xn_arr[np.argmax(en > tol)] if np.any(en > tol) else xn_arr[-1]
    return float(xn), float(xp)


def monte_carlo(sigmas, n_rows, rng):
    rows = []
    for s in sigmas:
        z = rng.normal(0.0, s, size=(n_rows, 4))
        a_s, a_t = softmax_rows(z), taylor_rows(z)
        tv = 0.5 * np.abs(a_s - a_t).sum(axis=1)
        rows.append(dict(
            sigma=float(s), tv_mean=float(tv.mean()), tv_p99=float(np.percentile(tv, 99)),
            frac_neg=float((a_t < 0).any(axis=1).mean()),
            top1_match=float((a_s.argmax(axis=1) == a_t.argmax(axis=1)).mean()),
        ))
    return rows


def plain_fmt(v, _pos=None):
    if v == 0:
        return "0"
    return f"{v:g}"


# ---------------------------------------------------------------------------
# 그림 1: 수학적 충실도
# ---------------------------------------------------------------------------
def fig_fidelity(args, P, T, out):
    """패널마다 별도 그림 (fig_a_curve, fig_b_error, fig_c_negative): 포스터/슬라이드에 원하는 배치로 놓을 수 있다."""
    from matplotlib.patches import Patch
    lw, ms = P["lw"], P["ms"]
    rng = np.random.default_rng(args.seed)

    x = np.linspace(-2.5, 2.5, 1001)
    a_soft, a_tay = element_curve(x)
    xn, xp = safe_interval(x, a_soft, a_tay, args.tol)

    sigmas = np.logspace(np.log10(0.03), np.log10(2.0), 16)
    mc = monte_carlo(sigmas, args.n_mc, rng)
    sg = np.array([r["sigma"] for r in mc])

    def save(fig, name):
        for ext in args.formats:
            fig.savefig(os.path.join(out, f"{name}.{ext}"))
        plt.close(fig)

    # (a) 한 원소의 가중치
    fig, ax = plt.subplots(figsize=P["fig2"])
    ax.axvspan(xn, xp, color=C_BAND, lw=0, zorder=0)
    ax.axvspan(-2.5, -1.0, color="#F3D9CC", lw=0, zorder=0)
    l1, = ax.plot(x, a_soft, color=C_SOFT, lw=lw)
    l2, = ax.plot(x, a_tay, color=C_TAYLOR, lw=lw, ls="--")
    ax.axhline(0, color=C_GREY, lw=lw / 4)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-0.3, 1.0)
    ax.set_xlabel(T["xa"])
    ax.set_ylabel(T["ya"])
    ax.set_title(T["title_a"], pad=12)
    handles = [l1, l2, Patch(facecolor=C_BAND, edgecolor=C_GREY, lw=1.0), Patch(facecolor="#F3D9CC", edgecolor=C_GREY, lw=1.0)]
    labels = [T["soft"], T["taylor"], T["safe"].format(tol=args.tol), T["neg"]]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.99), handlelength=1.6, labelspacing=0.3,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    fig.tight_layout()
    save(fig, "fig_a_curve")

    # (b) 입력 편차에 따른 softmax 와의 거리
    fig, ax = plt.subplots(figsize=P["fig2"])
    ax.plot(sg, [r["tv_mean"] for r in mc], color=C_TAYLOR, lw=lw, marker="o", ms=ms, label=T["mean"])
    ax.plot(sg, [r["tv_p99"] for r in mc], color=C_TAYLOR, lw=lw, ls=":", marker="s", ms=ms, label=T["p99"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([0.03, 0.1, 0.3, 1, 2])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(plain_fmt))
    ax.yaxis.set_major_formatter(FuncFormatter(plain_fmt))
    ax.set_xlabel(T["xb"])
    ax.set_ylabel(T["yb"])
    ax.set_title(T["title_b"], pad=12)
    ax.legend(loc="lower right", handlelength=2.2)
    fig.tight_layout()
    save(fig, "fig_b_error")

    # (c) 음수 가중치가 생기는 행의 비율
    fig, ax = plt.subplots(figsize=P["fig2"])
    ax.plot(sg, [100 * r["frac_neg"] for r in mc], color=C_TAYLOR, lw=lw, marker="o", ms=ms)
    ax.set_xscale("log")
    ax.set_xticks([0.03, 0.1, 0.3, 1, 2])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(plain_fmt))
    ax.set_ylim(-3, 103)
    ax.set_xlabel(T["xb"])
    ax.set_ylabel(T["neg_rows"] + " (%)")
    ax.set_title(T["title_c"], pad=12)
    fig.tight_layout()
    save(fig, "fig_c_negative")

    with open(os.path.join(out, "fidelity_curve.csv"), "w", encoding="utf-8") as f:
        f.write("sigma,tv_mean,tv_p99,frac_rows_negative,top1_match\n")
        for r in mc:
            f.write(f"{r['sigma']:.5f},{r['tv_mean']:.6f},{r['tv_p99']:.6f},{r['frac_neg']:.5f},{r['top1_match']:.5f}\n")
    return dict(tol=args.tol, safe_delta_neg=xn, safe_delta_pos=xp, taylor_negative_below_delta=-1.0,
                n_mc_rows_per_sigma=args.n_mc, mc=mc)


# ---------------------------------------------------------------------------
# 그림 2: 실제 입력에서 측정한 δ
# ---------------------------------------------------------------------------
def measured_delta(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import taylor_golden as tg
    w = tg.load_weights(args.weights)
    wi = tg.quantize(w)
    cfg = tg.Cfg(8, "nearest", "wrap")
    te = tg.load_test(args.data)
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(te["y"]), min(args.n_windows, len(te["y"])), replace=False)
    out, _ = tg.forward_int(te["Xq"][idx], wi, cfg)
    s = out["s"].astype(np.float64)
    m = out["mean"].astype(np.float64)
    delta = 4.0 * (s - m) / 256.0                       # (B, 4, 4)  A = 1/4 (1 + δ)
    return delta, te["y"][idx].astype(int)


def fig_measured(args, P, T, out, safe_lo, safe_hi):
    delta, y = measured_delta(args)
    safe = min(abs(safe_lo), abs(safe_hi))
    groups = {"normal": delta[y == 0], "anom": delta[y == 1]}
    stats = {}
    for k, d in groups.items():
        a = np.abs(d).reshape(-1)
        stats[k] = dict(
            n_windows=int(len(d)), mean_abs=float(a.mean()), p99=float(np.percentile(a, 99)),
            p999=float(np.percentile(a, 99.9)), max=float(a.max()),
            frac_delta_below_minus1=float((d < -1.0).mean()), frac_over_safe=float((a > safe).mean()), frac_exact_zero=float((a == 0).mean()),
            margin_safe_over_max=float(safe / max(a.max(), 1e-12)),
        )
    stats["safe_limit"] = safe

    lw = P["lw"]
    fig, ax = plt.subplots(figsize=P["fig2"])
    xmax = max(1.0, 1.3 * safe)
    for key, col, lab in (("normal", C_NORMAL, T["normal"]), ("anom", C_ANOM, T["anom"])):
        a = np.sort(np.abs(groups[key]).reshape(-1))
        if len(a) == 0:
            continue
        # ECDF: |delta| 가 x 이하인 원소의 비율 (δ=0 원소는 곡선의 시작 높이로 나타난다)
        xs = np.concatenate([[1e-4], a[a > 0], [xmax]])
        ys = np.concatenate([[(a == 0).mean()], (np.searchsorted(a, a[a > 0], side="right")) / len(a), [1.0]])
        ax.step(xs, ys, where="post", color=col, lw=lw, label=f"{lab} (n={len(groups[key]):,})")
    ax.axvline(safe, color=C_GREY, lw=lw * 0.8, ls="--", label=T["safe_m"] + f" {safe:.2f}")
    ax.set_xscale("log")
    ax.set_xlim(0.008, xmax)
    ax.set_ylim(0.5, 1.02)
    ax.set_xticks([0.01, 0.03, 0.1, 0.3, 1])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(plain_fmt))
    ax.set_xlabel(T["xm"])
    ax.set_ylabel(T["ym"])
    ax.set_title(T["title_m"], pad=14)
    ax.legend(loc="lower right", bbox_to_anchor=(0.80, 0.04), handlelength=1.8)
    fig.tight_layout()
    for ext in args.formats:
        fig.savefig(os.path.join(out, f"fig_measured.{ext}"))
    plt.close(fig)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=list(PRESETS), default="poster")
    ap.add_argument("--lang", choices=list(TEXT), default="ko")
    ap.add_argument("--out", default="fidelity_out")
    ap.add_argument("--formats", default="png,svg", help="쉼표로 구분 (png,svg,pdf)")
    ap.add_argument("--tol", type=float, default=0.02, help="안전 범위를 정하는 한 원소 가중치의 절대 오차 허용치")
    ap.add_argument("--n-mc", type=int, default=100000, help="σ 마다 뽑는 행 수")
    ap.add_argument("--weights", default=None, help="model_taylor_fp32.npz (측정 그림용)")
    ap.add_argument("--data", default=None, help="dataset 폴더 (dataset_test.npz, 측정 그림용)")
    ap.add_argument("--n-windows", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    os.makedirs(args.out, exist_ok=True)

    P = set_style(args.size)
    T = TEXT[args.lang]
    res = {"fidelity": fig_fidelity(args, P, T, args.out)}
    fid = res["fidelity"]
    print(f"[A] 한 원소 가중치 오차 <= {args.tol:g} 인 편차 범위: {fid['safe_delta_neg']:+.2f} ~ {fid['safe_delta_pos']:+.2f}  "
          f"(δ < -1 이면 Taylor 가중치가 음수)")
    for r in fid["mc"][::3]:
        print(f"    σ={r['sigma']:.2f}: TV 평균 {r['tv_mean']:.4f}, p99 {r['tv_p99']:.4f}, 음수 행 {100 * r['frac_neg']:.1f}%, "
              f"top-1 일치 {100 * r['top1_match']:.1f}%")

    if args.weights and args.data:
        res["measured"] = fig_measured(args, P, T, args.out, fid["safe_delta_neg"], fid["safe_delta_pos"])
        m = res["measured"]
        print(f"[B] 안전 범위 한계 |δ| = {m['safe_limit']:.2f}")
        for k, nm in (("normal", "정상"), ("anom", "이상")):
            s = m[k]
            print(f"    {nm}: 윈도우 {s['n_windows']:,}개, |δ| 평균 {s['mean_abs']:.4f}, p99 {s['p99']:.4f}, p99.9 {s['p999']:.4f}, "
                  f"최대 {s['max']:.4f}, δ=0 비율 {s['frac_exact_zero']:.3f}, δ<-1 비율 {s['frac_delta_below_minus1']:.5f}, 안전 범위 초과 {s['frac_over_safe']:.5f}, "
                  f"여유 {s['margin_safe_over_max']:.1f}배")
        with open(os.path.join(args.out, "measured_stats.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "fidelity_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(res["fidelity"], f, ensure_ascii=False, indent=2)
    print(f"저장: {args.out}  (fig_a_curve.*, fig_b_error.*, fig_c_negative.*" + (", fig_measured.*" if "measured" in res else "") + ")")


if __name__ == "__main__":
    main()