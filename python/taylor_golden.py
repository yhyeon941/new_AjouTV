#!/usr/bin/env python
"""
Taylor Attention (d_k 는 가중치 모양에서 읽음: 2 또는 4) 의 Q8.8 정수 골든 모델 + RTL 테스트 키트 생성기.
q88_golden.py / make_rtl_vectors.py 와 같은 폴더(python)에 둔다. 이 파일은 RTL 이 따라야 할 '명세'이다.

연산 규칙 (모든 값 16비트 signed, 소수부 8비트 = Q8.8. 곱은 16x16 -> 32비트, 누산은 int64 (RTL 은 34~36비트로 충분))
  rs(x, n)  = (x + 2^(n-1)) >>> n      --rounding nearest (기본).   --rounding trunc 이면 x >>> n  (기존 RTL 의 [23:8] 슬라이스)
  fit(x)    = 하위 16비트만 취함 (wrap, 기본)  또는 포화 (--overflow sat).  기존 RTL 의 [23:8] 슬라이스와 같은 wrap 이 기본.

  1. q = fit(rs(sum_d x[s][d] * Wq'[d][k], 8))        Wq' = round(gamma * Wq * 256)   (gamma 를 학습 후 Wq 에 흡수: 추론 때 gamma 곱셈 없음)
     k = fit(rs(sum_d x[s][d] * Wk [d][k], 8)),   v = fit(rs(sum_d x[s][d] * Wv[d][j], 8))     (q, k 는 4x d_k,  v 는 4x4)
  2. s[i][j] = fit(rs(sum_k q[i][k] * k[j][k], 17 - FA))      FA = --a-frac (기본 8). 17-FA = 9 : 곱 합을 2 로 나누는 것(>>>1) 포함
  3. mean[i] = fit(rs(sum_j s[i][j], 2))                       행 평균 = 합 / 4
  4. A[i][j] = fit( 2^(FA-2) + fit(s[i][j] - mean[i]) )        FA=8 이면 0x0040 + (s - mean).  곱셈 없음, exp/나눗셈/ROM 없음. 행합 ≈ 1.0 (정확히 1 은 아님: mean 의 반올림 오차 +-2 LSB)
  5. o[i][j] = fit(rs(sum_k A[i][k] * v[k][j], FA))            (FA=8 이면 기존 attn_output.v 와 같은 모듈)
  6. f = fit(o + x),  sq = fit(rs(f * f, 8))                   fc_layer 의 1단과 같음 (res_square)
  7. z   = fit( fit(rs(sum_{16} sq[n] * wfc[n], 8)) + b )     n = 센서*4 + 시간.   label = (z > 0x0080)  [signed 비교]
  8. cl[i] = fit( fit(rs(sum_t sq[i][t] * u[i][t], 8)) + ub[i] )     원인 head.  cause = argmax_i cl[i]  [signed 비교, 동점이면 작은 인덱스]
     sq 는 7 번과 같은 값을 공유 (제곱은 한 번만 계산). 추가 곱셈은 16개 (u), 누산기 4개, 4-입력 signed argmax.

메모리 파일 (모두 16비트 16진수, 한 줄에 한 워드; $readmemh)
  weights.mem      Wq'(4 x d_k) + Wk(4 x d_k) + Wv(4 x 4).  인덱스: Wq' = i*d_k + j, Wk = 4*d_k + i*d_k + j, Wv = 8*d_k + i*4 + j
  fc_weights.mem   wfc 16워드 (센서*4 + 시간)
  fc_extra.mem     b 1워드
  cause_u.mem      u 16워드 (센서*4 + 시간),  cause_b.mem  ub 4워드
테스트벡터 (윈도우마다 행 우선 한 줄씩): vec_n, vec_x(16), exp_q, exp_k, exp_v, exp_s(16), exp_mean(4), exp_aw(16: A), exp_ao(16),
  exp_sq(16), exp_z, exp_label, exp_cl(4), exp_cause

d_k 는 가중치 모양 (wq 의 열 수) 에서 읽는다. d_k=4 모델은 export_taylor_weights.py --only centered_gate,
d_k=2 모델은 --only cg_dk2 로 만든다. RTL 은 DK 파라미터가 같아야 한다 (tb 는 vsim -GDK=..., top 은 #(.DK(..))).
score 의 /2 (>>> 1) 는 d_k 와 무관하게 고정이다 (학습 모델도 같음).

사용법 (python 폴더에서)
  python taylor_golden.py --selftest                 (d_k=2 와 d_k=4 둘 다 점검)
  python taylor_golden.py --weights final_taylor/model_taylor_fp32.npz --data dataset_t_hard --out kit_taylor --eval-n 20000
  python taylor_golden.py --weights final_taylor/model_taylor_fp32.npz --data dataset_corr --no-kit --eval-n 20000
  python taylor_golden.py --weights final_taylor_dk4/model_taylor_fp32.npz --data dataset_t_hard --out kit_taylor_dk4 --eval-n 20000   (d_k=4)
  (가중치 파일은 export_taylor_weights.py 가 만든다.)
주의: --rounding nearest + gamma 흡수 조합은 exp_q88.py 에서 따로 평가하지 않았다 (trunc + 흡수, nearest + 비흡수만 평가).
      이 스크립트의 --eval-n 출력이 FP32 와 얼마나 맞는지 직접 보여 준다. --rounding trunc 로도 비교해 볼 것.
"""
import argparse
import json
import os
import sys

import numpy as np

LO, HI = -32768, 32767
THRESHOLD_Q88 = 0x0080


# ---------------------------------------------------------------------------
# 기본 도구 (q88_golden.py 와 같은 규칙)
# ---------------------------------------------------------------------------
def to_q88(x):
    return np.clip(np.round(np.asarray(x, dtype=np.float64) * 256.0), LO, HI).astype(np.int64)


def hexw(v):
    return f"{int(v) & 0xFFFF:04X}"


def wrap16(v):
    v = np.asarray(v, dtype=np.int64) & 0xFFFF
    return np.where(v >= 0x8000, v - 0x10000, v)


def load_mem(path):
    vals = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.split("//")[0].strip()
            for tok in line.split():
                vals.append(int(tok, 16))
    return np.array(vals, dtype=np.int64)


def write_words(path, arr):
    with open(path, "w") as f:
        for v in np.asarray(arr).reshape(-1):
            f.write(hexw(v) + "\n")


class Cfg:
    def __init__(self, a_frac=8, rounding="nearest", overflow="wrap"):
        self.a_frac, self.rounding, self.overflow = int(a_frac), rounding, overflow


def rs(x, n, rounding):
    if n <= 0:
        return x << (-n)
    if rounding == "nearest":
        x = x + (1 << (n - 1))
    return x >> n


def fit(x, cfg, stats, key):
    over = (x < LO) | (x > HI)
    stats[key] = max(stats.get(key, 0.0), float(np.mean(over)))
    if cfg.overflow == "sat":
        return np.clip(x, LO, HI)
    return wrap16(x)


# ---------------------------------------------------------------------------
# 가중치
# ---------------------------------------------------------------------------
def load_weights(path):
    z = np.load(path)
    w = {k: z[k].astype(np.float64) for k in ("wq", "wk", "wv", "wfc", "u", "ub")}
    w["b"] = float(z["b"])
    w["gamma"] = float(z["gamma"])
    return w


def quantize(w):
    """gamma 를 Wq 에 흡수한 Q8.8 정수 가중치"""
    return dict(wq=to_q88(w["gamma"] * w["wq"]), wk=to_q88(w["wk"]), wv=to_q88(w["wv"]), wfc=to_q88(w["wfc"]),
                b=int(to_q88(w["b"])), u=to_q88(w["u"]), ub=to_q88(w["ub"]))


def export_mem(out_dir, wi):
    os.makedirs(out_dir, exist_ok=True)
    write_words(os.path.join(out_dir, "weights.mem"), np.concatenate([wi["wq"].reshape(-1), wi["wk"].reshape(-1), wi["wv"].reshape(-1)]))
    write_words(os.path.join(out_dir, "fc_weights.mem"), wi["wfc"])
    write_words(os.path.join(out_dir, "fc_extra.mem"), [wi["b"]])
    write_words(os.path.join(out_dir, "cause_u.mem"), wi["u"])
    write_words(os.path.join(out_dir, "cause_b.mem"), wi["ub"])


def read_back(out_dir, dk):
    m = wrap16(load_mem(os.path.join(out_dir, "weights.mem")))
    return dict(wq=m[:4 * dk].reshape(4, dk), wk=m[4 * dk:8 * dk].reshape(4, dk), wv=m[8 * dk:].reshape(4, 4),
                wfc=wrap16(load_mem(os.path.join(out_dir, "fc_weights.mem"))),
                b=int(wrap16(load_mem(os.path.join(out_dir, "fc_extra.mem")))[0]),
                u=wrap16(load_mem(os.path.join(out_dir, "cause_u.mem"))).reshape(4, 4),
                ub=wrap16(load_mem(os.path.join(out_dir, "cause_b.mem"))))


# ---------------------------------------------------------------------------
# 정수 골든 모델
# ---------------------------------------------------------------------------
def forward_int(Xq, wi, cfg):
    """Xq: (B,4,4) Q8.8 정수 (센서 x 시간).  반환: 중간값 dict, 오버플로 비율 dict"""
    st, r, FA = {}, cfg.rounding, cfg.a_frac
    X = np.asarray(Xq, dtype=np.int64)
    q = fit(rs(np.einsum("bsd,dk->bsk", X, wi["wq"]), 8, r), cfg, st, "q")
    k = fit(rs(np.einsum("bsd,dk->bsk", X, wi["wk"]), 8, r), cfg, st, "k")
    v = fit(rs(np.einsum("bsd,dk->bsk", X, wi["wv"]), 8, r), cfg, st, "v")
    s = fit(rs(np.einsum("bik,bjk->bij", q, k), 17 - FA, r), cfg, st, "s")
    mean = fit(rs(s.sum(axis=-1, keepdims=True), 2, r), cfg, st, "mean")
    dev = fit(s - mean, cfg, st, "dev")
    A = fit((1 << (FA - 2)) + dev, cfg, st, "A")
    o = fit(rs(np.einsum("bik,bkj->bij", A, v), FA, r), cfg, st, "o")
    f = fit(o + X, cfg, st, "f")
    sq = fit(rs(f * f, 8, r), cfg, st, "sq")
    zacc = (sq.reshape(len(sq), 16) * wi["wfc"][None, :]).sum(axis=1)
    z = fit(fit(rs(zacc, 8, r), cfg, st, "zacc") + wi["b"], cfg, st, "z")
    cacc = (sq * wi["u"][None]).sum(axis=-1)
    cl = fit(fit(rs(cacc, 8, r), cfg, st, "cacc") + wi["ub"][None], cfg, st, "cl")
    return dict(q=q, k=k, v=v, s=s, mean=mean, A=A, o=o, sq=sq, z=z, label=(z > THRESHOLD_Q88).astype(np.int64),
                cl=cl, cause=cl.argmax(axis=1)), st


def forward_fp32(X, w):
    q, k, v = X @ w["wq"], X @ w["wk"], X @ w["wv"]
    s = np.einsum("bik,bjk->bij", q, k) / 2.0
    a = 0.25 + w["gamma"] * (s - s.mean(axis=-1, keepdims=True))
    o = a @ v
    sq = (o + X).reshape(len(X), 16) ** 2
    z = sq @ w["wfc"] + w["b"]
    cl = (sq.reshape(-1, 4, 4) * w["u"]).sum(axis=-1) + w["ub"]
    return z, cl, a


# ---------------------------------------------------------------------------
def edge_windows(rs_, n_random):
    ws = [np.zeros((4, 4)), np.full((4, 4), 0x7FFF), np.full((4, 4), -0x8000),
          np.full((4, 4), 256), np.full((4, 4), -256)]
    alt = np.zeros((4, 4))
    alt[::2, :] = 0x0200
    alt[1::2, :] = -0x0200
    ws.append(alt)
    for _ in range(n_random):
        ws.append(rs_.integers(-768, 768, size=(4, 4)))
    for _ in range(n_random // 2):
        ws.append(rs_.integers(-0x4000, 0x4000, size=(4, 4)))
    return np.array(ws, dtype=np.int64)


def load_test(data_dir):
    te = np.load(os.path.join(data_dir, "dataset_test.npz"))
    d = {k: te[k] for k in te.files}
    d["Xq"] = d["X_q88"].astype(np.int64) if "X_q88" in d else to_q88(d["X"])
    return d


def evaluate(w, wi, cfg, te, n, seed):
    from sklearn.metrics import roc_auc_score
    rs_ = np.random.default_rng(seed)
    idx = rs_.choice(len(te["y"]), min(n, len(te["y"])), replace=False)
    X, Xq, y = te["X"][idx].astype(np.float64), te["Xq"][idx], te["y"][idx]
    c = te["cause"][idx] if "cause" in te else None
    z32, cl32, _ = forward_fp32(X, w)
    out, st = forward_int(Xq, wi, cfg)
    z88 = out["z"] / 256.0
    m = (y == 1) & (c >= 0) if c is not None else None
    print(f"\n[평가] 윈도우 {len(idx):,}개 (Test)")
    print(f"  {'':<14}{'AUC':>8}{'원인 정확도':>12}{'경보율':>9}")
    print(f"  {'FP32':<14}{roc_auc_score(y, z32):>8.4f}{(float((cl32[m].argmax(1) == c[m]).mean()) if m is not None else float('nan')):>12.4f}{float((z32 > 0.5).mean()):>9.4f}")
    print(f"  {'Q8.8 정수':<14}{roc_auc_score(y, z88):>8.4f}{(float((out['cl'][m].argmax(1) == c[m]).mean()) if m is not None else float('nan')):>12.4f}{float((z88 > 0.5).mean()):>9.4f}")
    print(f"  FP32 와 경보 일치 {float(((z88 > 0.5) == (z32 > 0.5)).mean()):.4f}, z 평균 오차 {float(np.abs(z88 - z32).mean()):.4f}, "
          f"원인 일치 {float((out['cause'] == cl32.argmax(1)).mean()):.4f}")
    print("  오버플로 비율(단계별 최대): " + ", ".join(f"{k} {v:.4f}" for k, v in st.items() if v > 0) if any(v > 0 for v in st.values())
          else "  오버플로 없음 (모든 단계 16비트 안)")
    A = out["A"]
    print(f"  A 행합 (1.0 = {1 << cfg.a_frac}): 평균 {A.sum(axis=2).mean():.2f}, 범위 {A.sum(axis=2).min()}~{A.sum(axis=2).max()}"
          f"   |A-1/4| 평균 {np.abs(A - (1 << (cfg.a_frac - 2))).mean() / (1 << cfg.a_frac):.5f}")


def selftest(dk=2):
    rs_ = np.random.default_rng(0)
    print(f"##### 자체 점검: d_k = {dk} #####")
    w = dict(wq=rs_.normal(0, 0.4, (4, dk)), wk=rs_.normal(0, 0.4, (4, dk)), wv=rs_.normal(0, 0.8, (4, 4)),
             wfc=rs_.normal(0, 0.2, 16), u=rs_.normal(0, 0.2, (4, 4)), ub=rs_.normal(0, 0.1, 4), b=-0.3, gamma=0.1)
    X = rs_.normal(0, 0.6, (500, 4, 4))
    z32, cl32, a32 = forward_fp32(X, w)
    print("[1] gamma 흡수 대수 검증 (float): gamma*Wq 를 Wq 에 넣고 gamma=1 로 계산해도 같은가")
    w2 = dict(w, wq=w["gamma"] * w["wq"], gamma=1.0)
    z2, _, _ = forward_fp32(X, w2)
    print(f"    |z 차이| 최대 = {float(np.abs(z32 - z2).max()):.2e}  (0 에 가까워야 함)")
    print("[2] 정수 모델 vs float (작은 값, 오버플로 없는 범위)")
    wi = quantize(w)
    for rounding in ("nearest", "trunc"):
        out, st = forward_int(to_q88(X), wi, Cfg(8, rounding, "wrap"))
        print(f"    {rounding:<8}: |z 차이| 평균 {float(np.abs(out['z'] / 256.0 - z32).mean()):.4f}  최대 {float(np.abs(out['z'] / 256.0 - z32).max()):.4f}"
              f"   A 행합 {out['A'].sum(axis=2).min()}~{out['A'].sum(axis=2).max()} (기대 256 +- 2)"
              f"   오버플로 {max(st.values()):.4f}")
    print("[3] .mem 내보내기 / 읽기 왕복")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        export_mem(d, wi)
        rb = read_back(d, dk)
        ok = all(np.array_equal(rb[k], wi[k]) for k in ("wq", "wk", "wv", "wfc", "u", "ub")) and rb["b"] == wi["b"]
        print(f"    weights.mem {len(load_mem(os.path.join(d, 'weights.mem')))}워드 (기대 {8 * dk + 16}), 왕복 일치 = {ok}")
    print("[4] 원인 argmax 동점: 첫 번째 최댓값 인덱스 (RTL 의 >= 비교 트리와 같음)")
    print(f"    cl=[5,5,5,5] -> {int(np.array([[5, 5, 5, 5]]).argmax(1)[0])},  cl=[1,7,7,3] -> {int(np.array([[1, 7, 7, 3]]).argmax(1)[0])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--weights", default=None, help="export_taylor_weights.py 가 만든 model_taylor_fp32.npz")
    ap.add_argument("--data", default=None, help="dataset 폴더 (dataset_test.npz)")
    ap.add_argument("--out", default="kit_taylor")
    ap.add_argument("--no-kit", action="store_true", help=".mem/벡터를 쓰지 않고 평가만")
    ap.add_argument("--a-frac", type=int, default=8, help="A 와 s 의 소수부 비트 (기본 8 = Q8.8)")
    ap.add_argument("--rounding", choices=["nearest", "trunc"], default="nearest")
    ap.add_argument("--overflow", choices=["wrap", "sat"], default="wrap")
    ap.add_argument("--n-data", type=int, default=120)
    ap.add_argument("--n-random", type=int, default=60)
    ap.add_argument("--eval-n", type=int, default=0, help=">0 이면 Test 윈도우 N 개로 FP32 와 정수 모델을 비교")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.selftest:
        for dk_ in (2, 4):
            selftest(dk_)
        return
    if not args.weights:
        sys.exit("--weights 가 필요합니다 (또는 --selftest)")
    cfg = Cfg(args.a_frac, args.rounding, args.overflow)
    w = load_weights(args.weights)
    wi = quantize(w)
    dk = w["wq"].shape[1]
    gwq = np.abs(w["gamma"] * w["wq"])
    print(f"구조: d_k={dk}, gamma={w['gamma']:+.4f} (Wq 에 흡수), max|gamma*Wq|={gwq.max():.4f} = {gwq.max() * 256:.1f} LSB, "
          f"0 으로 반올림되는 원소 {float((np.round(gwq * 256) == 0).mean()):.2f}")
    print(f"설정: A 소수부 {cfg.a_frac}비트, 시프트 {cfg.rounding}, 오버플로 {cfg.overflow}")
    if args.data is None:
        sys.exit("--data 가 필요합니다")
    te = load_test(args.data)
    if args.eval_n > 0:
        evaluate(w, wi, cfg, te, args.eval_n, args.seed)
    if args.no_kit:
        return

    rs_ = np.random.default_rng(args.seed)
    export_mem(args.out, wi)
    idx = rs_.choice(len(te["y"]), min(args.n_data, len(te["y"])), replace=False)
    X = np.concatenate([te["Xq"][idx], edge_windows(rs_, args.n_random)])
    X = wrap16(X)
    out, st = forward_int(X, wi, cfg)
    n = len(X)
    write_words(os.path.join(args.out, "vec_n.mem"), [n])
    write_words(os.path.join(args.out, "vec_x.mem"), X)
    for nm in ("q", "k", "v", "s", "mean", "A", "o", "sq", "z", "label", "cl", "cause"):
        fn = {"A": "exp_aw", "o": "exp_ao"}.get(nm, f"exp_{nm}")
        write_words(os.path.join(args.out, fn + ".mem"), out[nm])
    meta = dict(d_k=dk, gamma=w["gamma"], a_frac=cfg.a_frac, rounding=cfg.rounding, overflow=cfg.overflow, n_windows=n,
                quantized={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in wi.items()},
                fp32={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in w.items()}, overflow_rates=st)
    with open(os.path.join(args.out, "taylor_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n키트 생성: {args.out}  (윈도우 {n}개 = 데이터 {len(idx)} + 경계/무작위 {n - len(idx)}), 이상 판정 {int(out['label'].sum())}개")
    print("오버플로 비율(경계 윈도우 포함): " + ", ".join(f"{k} {v:.4f}" for k, v in st.items() if v > 0) or "없음")
    print("  경계 윈도우(0x7FFF 등)는 의도적으로 wrap 을 일으킨다. RTL 이 같은 값을 내는지 비트 단위로 확인하는 용도다.")


if __name__ == "__main__":
    main()