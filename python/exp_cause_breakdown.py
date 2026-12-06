#!/usr/bin/env python
"""
[실험] 원인 센서 정확도 분해 (exp_q88.py, exp_cause.py, exp_arch_compare.py 와 같은 폴더에 둔다)

가설: t_hard 의 원인 정확도가 0.68 근처에서 멈추는 것은 모델 용량 문제가 아니라,
      원인이 본질적으로 모호한 이상(작은 효과, 특정 이상 유형)이 데이터에 섞여 있기 때문이다.
      (학습한 head 와 학습하지 않은 loo 가 거의 같은 값에서 멈춘 것이 근거)

확인하는 것 (이상 윈도우만, 시작값별 정확도의 평균)
  1. top-1 / top-2 정확도     방법: head, loo, contrib
  2. 이상 유형별 정확도        t: offset / ramp / swap_cond ,  corr: 쌍(pair)별
  3. 효과 크기(eff) 4분위별    효과가 작을수록 정확도가 낮아지는가 (낮으면 라벨이 본질적으로 모호하다는 증거)
  4. 정답 센서별 혼동행렬      head 기준, 행 = 정답 센서, 열 = 예측 센서 (비율)

사용법 (python 폴더에서; exp_q88.py 와 같은 --cache 를 쓰면 재학습하지 않는다)
  python exp_cause_breakdown.py --data dataset_t --eval-data dataset_t_hard --out breakdown_t
  python exp_cause_breakdown.py --data dataset_corr --out breakdown_corr
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_arch_compare as ac  # noqa: E402
import exp_cause as ec  # noqa: E402
import exp_q88 as eq  # noqa: E402

eh = ac.eh
METHODS = ("head", "loo", "contrib")


def groups_of(te, m, bench):
    """이상 윈도우(마스크 m) 를 묶는 방법들: {분류명: {그룹명: bool 배열}}"""
    out = {}
    at = te["atype"][m]
    if len(np.unique(at)) > 1:
        names = {t: (eh.ATYPES[t] if bench == "t" and 0 <= t < len(eh.ATYPES) else f"atype{t}") for t in np.unique(at)}
        out["이상 유형"] = {names[t]: at == t for t in np.unique(at)}
    elif "pair" in te and te["pair"].ndim == 1:
        pr = te["pair"][m]
        out["센서 쌍(pair)"] = {f"pair{p}": pr == p for p in np.unique(pr)}
    if "eff" in te:
        e = te["eff"][m]
        qs = np.quantile(e, [0, 0.25, 0.5, 0.75, 1.0])
        out["효과 크기(eff) 4분위"] = {f"Q{i + 1} ({qs[i]:.2f}~{qs[i + 1]:.2f})":
                                     (e >= qs[i]) & ((e <= qs[i + 1]) if i == 3 else (e < qs[i + 1])) for i in range(4)}
    return out


def acc_topk(score, c, k):
    order = np.argsort(-score, axis=1)[:, :k]
    return float((order == c[:, None]).any(axis=1).mean())


def main():
    ap = eq.build_parser()
    args = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    os.makedirs(args.out, exist_ok=True)
    names = [s.strip() for s in args.only.split(",")]
    tr, va, te, bench = eq.load_data(args)
    m = ec.anom_mask(te)
    c = te["cause"][m]
    Xa = te["X"][m]
    grp = groups_of(te, m, bench)
    print(f"벤치마크 유형: {bench}  이상 윈도우 {int(m.sum()):,}  구조 {names}  시작값 {args.seeds}회  cause-weight {args.cause_weight}", flush=True)
    result = {}
    for name in names:
        per = []
        conf = np.zeros((4, 4))
        for s in range(args.seeds):
            model, v_auc, ep, cached = eq.get_model(name, tr, va, args, args.seed + s)
            sc = ec.cause_scores(model, Xa)
            rec = {}
            for me in METHODS:
                rec[me] = dict(top1=acc_topk(sc[me], c, 1), top2=acc_topk(sc[me], c, 2))
                for cat, gs in grp.items():
                    for gname, mask in gs.items():
                        rec[me][f"{cat}|{gname}"] = (float((sc[me][mask].argmax(1) == c[mask]).mean()),
                                                     acc_topk(sc[me][mask], c[mask], 2), int(mask.sum()))
            pred = sc["head"].argmax(1)
            for t in range(4):
                for p in range(4):
                    conf[t, p] += float(((c == t) & (pred == p)).sum())
            per.append(rec)
            print(f"  [{name}] 시작값 {s + 1}/{args.seeds}: head top-1 {rec['head']['top1']:.3f} top-2 {rec['head']['top2']:.3f}"
                  f"{' (캐시)' if cached else ''}", flush=True)
        result[name] = dict(per_seed=per, confusion=conf.tolist())

    for name in names:
        per = result[name]["per_seed"]
        print(f"\n=== [{name}] 원인 센서 정확도 분해 (시작값 {len(per)}회 평균) ===")
        print(f"{'방법':<10}{'top-1':>14}{'top-2':>14}")
        for me in METHODS:
            a1 = np.array([p[me]["top1"] for p in per])
            a2 = np.array([p[me]["top2"] for p in per])
            print(f"{me:<10}{a1.mean():>8.3f}±{a1.std():.3f}{a2.mean():>8.3f}±{a2.std():.3f}")
        for cat, gs in grp.items():
            print(f"\n  [{cat}]  (head / loo 의 top-1, top-2, 개수)")
            for gname in gs:
                key = f"{cat}|{gname}"
                h = np.array([p["head"][key][:2] for p in per]).mean(axis=0)
                l = np.array([p["loo"][key][:2] for p in per]).mean(axis=0)
                n = per[0]["head"][key][2]
                print(f"    {gname:<24} head {h[0]:.3f} / {h[1]:.3f}   loo {l[0]:.3f} / {l[1]:.3f}   n={n:,}")
        cf = np.array(result[name]["confusion"])
        cf = cf / np.maximum(cf.sum(axis=1, keepdims=True), 1)
        print("\n  혼동행렬 (head, 행=정답 센서, 열=예측 센서, 비율)")
        print("            " + "".join(f"예측{p:>3}  " for p in range(4)))
        for t in range(4):
            print(f"    정답 {t}   " + "".join(f"{cf[t, p]:>7.3f}  " for p in range(4)))

    print("\n읽는 법")
    print("  - top-2 가 top-1 보다 많이 높으면 '정답을 한 쌍 안에서는 좁히지만 둘 중 어느 쪽인지 모호'하다는 뜻이다.")
    print("  - 효과 크기 하위 4분위의 정확도가 낮고 상위 4분위가 높으면, 천장은 모델이 아니라 라벨(작은 효과)의 한계다.")
    print("  - 특정 이상 유형만 낮으면 그 유형의 원인 정의가 모호하다 (예: ramp 는 첫 시점이 변하지 않는다).")
    print("  - 혼동행렬이 특정 센서 쌍으로 몰려 있으면 그 쌍의 구분이 어려운 것이다.")
    with open(os.path.join(args.out, "breakdown_results.json"), "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), bench=bench, result=result), f, ensure_ascii=False, indent=2, default=float)
    print(f"\n저장: {args.out}/breakdown_results.json")


if __name__ == "__main__":
    main()