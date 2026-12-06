#!/usr/bin/env python
"""
[실험] Taylor Attention 의 Q8.8 정수 에뮬레이션 (exp_arch_compare.py, exp_cause.py 와 같은 폴더에 둔다)

묻는 것
  1. A 의 입력 의존 편차(표준편차 0.002~0.005)가 Q8.8 의 최소 단위(1/256 = 0.0039)보다 작다.
     A 를 Q8.8 로 저장하면 편차가 사라져 사실상 uniform 이 되는가?  (편차 생존율)
  2. A 를 더 많은 소수부 비트로 계산하면(분해 계산) 편차가 살아남고, 그것이 AUC/원인 정확도에 기여하는가?
  3. γ 를 Wq 에 흡수하면(Wq' = γ Wq, 값이 매우 작음) Q8.8 가중치로 표현할 수 있는가?
  4. FP32 대비 AUC, 원인(head) 정확도, 경보 일치율은 얼마나 달라지는가?

정수 연산은 q88_golden.py 와 같은 규칙: 곱 -> 누산(int64, RTL 은 34비트) -> 한 번에 >> 8, 16비트 포화(기본) 또는 wrap.
구조(Taylor Attention):  Q,K,V = X W (Q8.8) ; s = (Q K^T)/2 ; sc = s - 행평균(s) ;
                         A = 1/4 + gamma * sc ; O = A V ; F = O + X ; sq = F*F ; z = sum(sq*wfc) + b ; 원인 head = sum_t(sq*u)+ub

비교 구성
  FP32                          학습된 PyTorch 모델 그대로
  Q8.8, A 8비트                  A 를 Q8.8 로 저장 (가장 단순한 RTL)
  Q8.8, A 12 / 16비트            A 만 소수부 비트를 늘려 계산 (분해 계산과 같은 효과)
  Q8.8, A 16비트, gamma 8비트     gamma 도 Q8.8 로 저장하면 어떻게 되는가
  Q8.8, A 16비트, 반올림          정수 시프트를 내림(trunc)이 아니라 반올림으로
  Q8.8, gamma 를 Wq 에 흡수       Wq' = round(gamma*Wq*256) (추론 때 gamma 곱셈 없음)
  Q8.8, A=1/4 고정               편차를 아예 없앤 uniform. 위 구성과의 차이가 '편차의 기여'

사용법 (python 폴더에서)
  python exp_q88.py --data dataset_t --eval-data dataset_t_hard --out q88_t
  python exp_q88.py --data dataset_corr --out q88_corr
  전체 일괄 실행: run_q88.ps1
학습된 모델은 --cache 폴더에 저장돼 같은 설정으로 다시 돌리면 재학습하지 않는다.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_arch_compare as ac  # noqa: E402
import exp_cause as ec  # noqa: E402

eh = ac.eh


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_corr")
    ap.add_argument("--eval-data", default=None)
    ap.add_argument("--out", default="q88_out")
    ap.add_argument("--only", default="centered_gate,cg_dk2")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--hw-penalty", type=float, default=0.1)
    ap.add_argument("--hw-limit", type=float, default=64.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cause-weight", type=float, default=0.3)
    ap.add_argument("--cache", default="q88_cache")
    ap.add_argument("--wrap", action="store_true", help="16비트 포화 대신 wrap (RTL 의 [23:8] 슬라이스와 같은 동작)")
    return ap


def load_data(args):
    tr, va = eh.load_split(args.data, "train"), eh.load_split(args.data, "val")
    te = eh.load_split(args.eval_data or args.data, "test")
    bench = "corr" if "maha" in te else "t"
    return tr, va, te, bench


def get_model(name, tr, va, args, seed):
    """학습하거나(처음) 캐시에서 읽는다. 반환: model, val_auc, epoch, 캐시사용여부"""
    import torch
    os.makedirs(args.cache, exist_ok=True)
    tag = os.path.basename(os.path.normpath(args.data))
    path = os.path.join(args.cache, f"{tag}_{name}_cw{args.cause_weight}_ep{args.epochs}_s{seed}.pt")
    if os.path.exists(path):
        ck = torch.load(path, map_location="cpu")
        model = ec.make_cause_net(name)
        model.load_state_dict(ck["state"])
        return model, float(ck["val_auc"]), int(ck["epoch"]), True
    model, v_auc, ep = ec.train_one(name, tr, va, args, seed)
    torch.save(dict(state=model.state_dict(), val_auc=v_auc, epoch=ep), path)
    return model, v_auc, ep, False


# ---------------------------------------------------------------------------
# Q8.8 정수 연산
# ---------------------------------------------------------------------------
LO, HI = -32768, 32767


def to_q(x):
    return np.clip(np.round(np.asarray(x, dtype=np.float64) * 256.0), LO, HI).astype(np.int64)


def shr(x, n, rnd):
    """산술 오른쪽 시프트. rnd='nearest' 면 반올림(절반은 올림), 'trunc' 면 내림(RTL 의 >>> 와 같음)."""
    if n <= 0:
        return x << (-n)
    if rnd == "nearest":
        x = x + (1 << (n - 1))
    return x >> n


def fit16(x, cnt, key, wrap):
    over = (x < LO) | (x > HI)
    cnt[key] = max(cnt.get(key, 0.0), float(over.mean()))
    if wrap:
        v = x & 0xFFFF
        return np.where(v >= 0x8000, v - 0x10000, v)
    return np.clip(x, LO, HI)


def extract(model):
    b = model.base
    g = lambda t: t.detach().cpu().numpy().astype(np.float64)
    w = dict(wq=g(b.wq), wv=g(b.wv), wfc=g(b.wfc), b=float(b.b.detach()), u=g(model.u), ub=g(model.ub),
             gamma=float(b.gamma.detach()))
    w["wk"] = g(b.wk) if hasattr(b, "wk") else w["wq"].copy()    # Wq=Wk 공유 구조
    return w


def prepare(w, cfg):
    GB = cfg["GB"]
    wi = dict(wq=to_q(w["wq"]), wk=to_q(w["wk"]), wv=to_q(w["wv"]), wfc=to_q(w["wfc"]), u=to_q(w["u"]),
              ub=to_q(w["ub"]), b=int(to_q(w["b"])))
    if cfg.get("absorb"):
        wi["wq"] = to_q(w["gamma"] * w["wq"])                    # gamma 를 Wq 에 흡수 -> 추론 때 gamma 곱셈 없음
        wi["gamma_int"] = 1 << GB                                # gamma = 1
    else:
        wi["gamma_int"] = int(round(w["gamma"] * (1 << GB)))
    return wi


def q88_forward(Xq, wi, cfg, wrap):
    """Xq: (B,4,4) Q8.8 정수. 반환: z(Q8.8 정수), cl(원인 로짓, Q8.8 정수), 통계"""
    rnd, FA, GB = cfg["rnd"], cfg["FA"], cfg["GB"]
    cnt = {}
    q = fit16(shr(np.einsum("bsd,dk->bsk", Xq, wi["wq"]), 8, rnd), cnt, "q", wrap)
    k = fit16(shr(np.einsum("bsd,dk->bsk", Xq, wi["wk"]), 8, rnd), cnt, "k", wrap)
    v = fit16(shr(np.einsum("bsd,dk->bsk", Xq, wi["wv"]), 8, rnd), cnt, "v", wrap)
    s = fit16(shr(np.einsum("bik,bjk->bij", q, k), 9, rnd), cnt, "s", wrap)     # (q.k)/2 -> Q8.8
    base = 1 << (FA - 2)                                                          # 1/4 (소수부 FA 비트)
    if cfg.get("uniform"):
        A = np.full(s.shape, base, dtype=np.int64)
    else:
        mean = shr(s.sum(axis=-1, keepdims=True), 2, rnd)                         # 행 평균 = 합/4
        sc = s - mean
        dev = shr(wi["gamma_int"] * sc, GB + 8 - FA, rnd)                         # gamma*sc 를 소수부 FA 비트로
        A = base + dev
    o = fit16(shr(np.einsum("bik,bkj->bij", A, v), FA, rnd), cnt, "o", wrap)      # 누산 후 한 번에 >> FA
    f = fit16(o + Xq, cnt, "f", wrap)
    sq = fit16(shr(f * f, 8, rnd), cnt, "sq", wrap)
    z = fit16(shr((sq.reshape(len(sq), 16) * wi["wfc"][None, :]).sum(axis=1), 8, rnd) + wi["b"], cnt, "z", wrap)
    cl = fit16(shr((sq * wi["u"][None]).sum(axis=-1), 8, rnd) + wi["ub"][None], cnt, "cl", wrap)
    st = dict(a_surv=float(np.mean(A != base)), a_dev=float(np.abs(A - base).mean() / (1 << FA)),
              sat=max(cnt.values()) if cnt else 0.0)
    return z, cl, st


CONFIGS = [
    ("Q8.8, A 8비트 (그대로 저장)", dict(FA=8, GB=16, rnd="trunc")),
    ("Q8.8, A 12비트", dict(FA=12, GB=16, rnd="trunc")),
    ("Q8.8, A 16비트", dict(FA=16, GB=16, rnd="trunc")),
    ("Q8.8, A 16비트, gamma 8비트", dict(FA=16, GB=8, rnd="trunc")),
    ("Q8.8, A 16비트, 반올림", dict(FA=16, GB=16, rnd="nearest")),
    ("Q8.8, gamma 를 Wq 에 흡수 (A 16비트)", dict(FA=16, GB=16, rnd="trunc", absorb=True)),
    ("Q8.8, A=1/4 고정 (편차 제거)", dict(FA=16, GB=16, rnd="trunc", uniform=True)),
]


def evaluate_one(model, w, te, bench, wrap):
    """한 모델: FP32 와 각 Q8.8 구성의 결과 dict 목록"""
    m = ec.anom_mask(te)
    c = te["cause"][m]
    z32 = ac.predict(model.base, te["X"])
    rows = [dict(name="FP32 (기준)", auc=ac.metrics(z32, te, bench)["auc"], head=ec.head_acc(model, te),
                 agree=1.0, z_mae=0.0, a_surv=float("nan"), a_dev=float("nan"), sat=0.0)]
    Xq = to_q(te["X"])
    for name, cfg in CONFIGS:
        wi = prepare(w, cfg)
        z, cl, st = q88_forward(Xq, wi, cfg, wrap)
        zf = z / 256.0
        rows.append(dict(name=name, auc=ac.metrics(zf, te, bench)["auc"], head=float((cl[m].argmax(1) == c).mean()),
                         agree=float(((zf > 0.5) == (z32 > 0.5)).mean()), z_mae=float(np.abs(zf - z32).mean()), **st))
    return rows


def gamma_info(w):
    wq_abs = w["gamma"] * w["wq"]
    return dict(gamma=w["gamma"], max_abs_gwq=float(np.abs(wq_abs).max()),
                lsb_ratio=float(np.abs(wq_abs).max() * 256.0),
                zero_frac=float((np.round(wq_abs * 256.0) == 0).mean()))


def main():
    ap = build_parser()
    args = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    os.makedirs(args.out, exist_ok=True)
    names = [s.strip() for s in args.only.split(",")]
    tr, va, te, bench = load_data(args)
    print(f"벤치마크 유형: {bench}  평가 {len(te['y']):,}  구조 {names}  시작값 {args.seeds}회  cause-weight {args.cause_weight}"
          f"  {'wrap' if args.wrap else '16비트 포화'}", flush=True)
    result = {}
    for name in names:
        t0 = time.time()
        per_seed, gam = [], []
        for s in range(args.seeds):
            model, v_auc, ep, cached = get_model(name, tr, va, args, args.seed + s)
            w = extract(model)
            gam.append(gamma_info(w))
            rows = evaluate_one(model, w, te, bench, args.wrap)
            per_seed.append(rows)
            print(f"  [{name}] 시작값 {s + 1}/{args.seeds}: val AUC {v_auc:.3f} (epoch {ep}{', 캐시' if cached else ''})  "
                  f"FP32 AUC {rows[0]['auc']:.3f}  A 16비트 {rows[3]['auc']:.3f}  A=1/4 {rows[-1]['auc']:.3f}", flush=True)
        result[name] = dict(per_seed=per_seed, gamma=gam)
        print(f"[{name}] {time.time() - t0:.0f}초", flush=True)

    for name in names:
        ps = result[name]["per_seed"]
        n = len(ps[0])
        print(f"\n=== [{name}] Q8.8 에뮬레이션 (시작값 {len(ps)}회 평균±편차) ===")
        print(f"{'구성':<38}{'탐지 AUC':>14}{'원인(head)':>14}{'경보 일치':>11}{'z 평균오차':>11}{'A 편차 생존율':>13}{'|A-1/4| 평균':>13}{'포화율':>8}")
        for i in range(n):
            col = lambda key: np.array([p[i][key] for p in ps])
            ms = lambda key: f"{col(key).mean():.3f}±{col(key).std():.3f}"
            surv = "-" if np.isnan(col("a_surv")).all() else f"{col('a_surv').mean():.3f}"
            dev = "-" if np.isnan(col("a_dev")).all() else f"{col('a_dev').mean():.5f}"
            print(f"{ps[0][i]['name']:<38}{ms('auc'):>14}{ms('head'):>14}{col('agree').mean():>11.3f}{col('z_mae').mean():>11.3f}"
                  f"{surv:>13}{dev:>13}{col('sat').mean():>8.4f}")
        d_auc = np.array([p[3]["auc"] - p[-1]["auc"] for p in ps])
        d_head = np.array([p[3]["head"] - p[-1]["head"] for p in ps])
        print(f"  A 16비트 - A=1/4 고정 (편차의 기여): AUC {d_auc.mean():+.4f}±{d_auc.std():.4f}, 원인 {d_head.mean():+.4f}±{d_head.std():.4f}")
        d8 = np.array([p[1]["auc"] - p[-1]["auc"] for p in ps])
        print(f"  A 8비트  - A=1/4 고정 (Q8.8 그대로 저장):  AUC {d8.mean():+.4f}±{d8.std():.4f}")
        print("  gamma 를 Wq 에 흡수했을 때 (시작값별): gamma, max|gamma*Wq|, 그 값이 1 LSB(1/256) 의 몇 배인가, 반올림 후 0 이 되는 비율")
        for i, g in enumerate(result[name]["gamma"]):
            print(f"    시작값 {i + 1}: gamma {g['gamma']:+.4f}  max|gWq| {g['max_abs_gwq']:.4f}  = {g['lsb_ratio']:.1f} LSB  0 비율 {g['zero_frac']:.2f}")

    print("\n읽는 법")
    print("  - 'A 편차 생존율' 이 0 에 가까우면 A 가 Q8.8 로 저장될 때 편차가 사라지고 사실상 uniform 이 된다.")
    print("  - 'A 16비트 - A=1/4 고정' 이 시작값 편차 안이면 Q8.8 에서도 편차는 AUC/원인 정확도에 기여하지 않는다 (FP32 스왑 테스트와 같은 결론).")
    print("  - 'FP32 vs A 16비트' 가 작으면 Q8.8 양자화 자체는 문제가 아니다. 크면 중간 단계 값 범위/가중치 양자화를 점검한다.")
    print("  - 'gamma 흡수' 줄이 크게 나쁘고 max|gWq| 가 몇 LSB 안 되면, Wq 에 흡수하지 말고 gamma 를 별도 상수로 두어야 한다.")
    with open(os.path.join(args.out, "q88_results.json"), "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), bench=bench, result=result), f, ensure_ascii=False, indent=2, default=float)
    print(f"\n저장: {args.out}/q88_results.json")


if __name__ == "__main__":
    main()