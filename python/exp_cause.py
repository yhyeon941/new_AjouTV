#!/usr/bin/env python
"""
[실험] 원인 센서 식별 방법 비교 (exp_arch_compare.py 와 같은 폴더에 둔다)

배경: 기존 방식(attention 열합 argmax)은 uniform 구조에서는 열합이 전부 1.0 이라 쓸 수 없다.
      구조를 바꿔도 '어느 센서가 이상 원인인가'를 맞출 수 있는지, 어떤 방법이 하드웨어에 싸고 정확한지 비교한다.

원인 센서 방법 (이상 윈도우만 평가, 정답은 데이터의 cause, 무작위는 0.25)
  contrib  센서별 기여 argmax_i sum_t w[i,t] * F[i,t]^2.  머리(z = sum w F^2 + b)의 중간 곱을 센서별로 묶어 합친 것.
           추가 곱셈 0, 센서별 부분합 4개 + 4-입력 argmax 만 필요. 학습은 탐지 손실만 사용 (원인 라벨 불필요)
  loo      센서 i 를 정상값(0)으로 바꿨을 때 점수 감소가 가장 큰 센서. 머리를 5번 계산해야 해서 비용 큼 (상한 참고용)
  colsum   기존 방식: attention 열합 argmax (attn 구조만 해당; uniform 은 불가)
  head     원인 전용 가중치 u[i,t] 를 둔 센서별 로짓 sum_t u[i,t] F[i,t]^2 + b_i 를 CE 로 함께 학습 (--cause-weight > 0 일 때만).
           원인 라벨(합성 이상의 주입 센서)을 학습에 쓴다. 추가 곱셈 16 + 4-입력 argmax
  energy   참고 기준선: 모델 없이 sum_t x[i,t]^2 가 가장 큰 센서 (모델이 이것보다 나아야 의미가 있다)

사용법
  python exp_cause.py --data dataset_t --eval-data dataset_t_hard --out cause_t_w0 --cause-weight 0
  python exp_cause.py --data dataset_t --eval-data dataset_t_hard --out cause_t_w1 --cause-weight 1
  python exp_cause.py --data dataset_corr --out cause_corr_w0 --cause-weight 0
  python exp_cause.py --data dataset_corr --out cause_corr_w1 --cause-weight 1
  전체 일괄 실행: run_cause_experiments.ps1
다중 작업(--cause-weight > 0)의 모델 선택 점수는 (Val AUC + Val 원인 정확도) / 2, 아니면 Val AUC.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_arch_compare as ac  # noqa: E402

eh = ac.eh
SUPPORTED_FRONTS = ("attn", "attn2", "uniform", "raw")


def anom_mask(d):
    return (d["y"] == 1) & (d["cause"] >= 0)


def make_cause_net(name):
    import torch
    import torch.nn as nn

    if ac.STRUCTS[name]["front"] not in SUPPORTED_FRONTS:
        raise SystemExit(f"{name}: 센서별 분해가 안 되는 구조라 원인 실험에서 제외 (가능: attn/uniform/raw 계열)")
    base = ac.make_net(name)

    class CauseNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.u = nn.Parameter(torch.randn(4, 4) * 0.1)      # 원인 전용 가중치 (sensor x time)
            self.ub = nn.Parameter(torch.zeros(4))

        def forward(self, x):
            z, st = self.base(x)
            sq = st["sq"].reshape(-1, 4, 4)
            cl = (sq * self.u).sum(-1) + self.ub
            return z, st, cl

    return CauseNet()


def head_acc(model, d, batch=4096):
    import torch
    m = anom_mask(d)
    X, c = d["X"][m], d["cause"][m]
    model.eval()
    pred = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            pred.append(model(torch.tensor(X[i:i + batch], dtype=torch.float32))[2].argmax(1).numpy())
    return float((np.concatenate(pred) == c).mean())


def train_one(name, tr, va, args, seed):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_cause_net(name)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    Xtr = torch.tensor(tr["X"], dtype=torch.float32)
    ytr = torch.tensor(tr["y"], dtype=torch.float32)
    ctr = torch.tensor(tr["cause"], dtype=torch.long)
    n = len(Xtr)
    best = (-1.0, None, 0, 0.0)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            z, st, cl = model(Xtr[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(z - 0.5, ytr[idx])
            if args.cause_weight > 0:
                m = (ytr[idx] == 1) & (ctr[idx] >= 0)
                if bool(m.any()):
                    loss = loss + args.cause_weight * nn.functional.cross_entropy(cl[m], ctr[idx][m])
            if args.hw_penalty > 0:
                loss = loss + args.hw_penalty * sum(torch.relu(t.abs() - args.hw_limit).pow(2).mean() for t in st.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
        v_auc = eh.auc(va["y"], ac.predict(model.base, va["X"]))
        v_cause = head_acc(model, va) if args.cause_weight > 0 else 0.0
        score = 0.5 * (v_auc + v_cause) if args.cause_weight > 0 else v_auc
        if score > best[0]:
            best = (score, copy.deepcopy(model.state_dict()), ep, v_auc)
        elif ep - best[2] >= args.patience:
            break
    model.load_state_dict(best[1])
    return model, best[3], best[2]


def cause_scores(model, X, batch=4096):
    """이상 윈도우 X (N,4,4) 에 대한 방법별 (N,4) 점수"""
    import torch
    model.eval()
    base = model.base
    out = {"contrib": [], "loo": [], "colsum": [], "head": []}
    with torch.no_grad():
        w = base.wfc.reshape(4, 4)                                # [센서, 시간]
        for i in range(0, len(X), batch):
            x = torch.tensor(X[i:i + batch], dtype=torch.float32)
            z, st, cl = model(x)
            sq = st["sq"].reshape(-1, 4, 4)
            out["contrib"].append((sq * w).sum(-1).numpy())
            drops = []
            for r in range(4):
                xr = x.clone()
                xr[:, r, :] = 0.0                                 # 표준화 데이터라 0 = 학습 평균
                drops.append((z - base(xr)[0]).numpy())
            out["loo"].append(np.stack(drops, 1))
            if "a" in st:
                out["colsum"].append(st["a"].sum(dim=1).numpy())    # 열합: 열 j 가 받은 가중치 총합
            out["head"].append(cl.numpy())
    return {k: np.concatenate(v) for k, v in out.items() if v}


def evaluate_model(model, te, bench):
    """전체 모델(full)과, 추론 때 A 를 1/4 로 고정한 배포용 uniform(uniform) 두 가지로 평가"""
    out = {}
    m = anom_mask(te)
    c = te["cause"][m]
    for tag, force in (("full", False), ("uniform", True)):
        model.base.force_uniform = force
        zt = ac.predict(model.base, te["X"])
        auc = ac.metrics(zt, te, bench)["auc"]
        sc = cause_scores(model, te["X"][m])
        if force:
            sc.pop("colsum", None)                                # A=1/4 이면 열합이 전부 같아 의미 없음
        out[tag] = dict(auc=auc, acc={k: float((v.argmax(1) == c).mean()) for k, v in sc.items()})
    model.base.force_uniform = False
    return out


def fmt(vals):
    return f"{np.mean(vals):.3f}±{np.std(vals):.3f}" if len(vals) else "   -   "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_corr")
    ap.add_argument("--eval-data", default=None)
    ap.add_argument("--out", default="cause_out")
    ap.add_argument("--only", default="softmax,uniform,centered_gate")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--hw-penalty", type=float, default=0.1)
    ap.add_argument("--hw-limit", type=float, default=64.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cause-weight", type=float, default=0.0, help="0: 탐지만 학습, >0: 원인 CE 를 함께 학습")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    os.makedirs(args.out, exist_ok=True)
    names = [s.strip() for s in args.only.split(",")]
    for nm in names:
        if nm not in ac.STRUCTS:
            raise SystemExit(f"알 수 없는 구조 {nm}. 가능: {', '.join(ac.STRUCTS)}")
    tr, va = eh.load_split(args.data, "train"), eh.load_split(args.data, "val")
    te = eh.load_split(args.eval_data or args.data, "test")
    for nm, d in (("train", tr), ("val", va), ("test", te)):
        if "cause" not in d:
            raise SystemExit(f"{nm} 데이터에 cause 가 없다")
    bench = "corr" if "maha" in te else "t"
    m = anom_mask(te)
    energy = float(((te["X"][m] ** 2).sum(-1).argmax(1) == te["cause"][m]).mean())
    print(f"벤치마크 유형: {bench}  이상 윈도우(Test) {int(m.sum()):,}개  cause-weight {args.cause_weight}")
    print(f"참고 기준선: 무작위 0.250, 모델 없이 에너지 최대 센서 {energy:.3f}")

    rows = []
    for name in names:
        t0 = time.time()
        runs = []
        for s in range(args.seeds):
            model, v_auc, ep = train_one(name, tr, va, args, args.seed + s)
            ev = evaluate_model(model, te, bench)
            runs.append(dict(seed=args.seed + s, val_auc=v_auc, epoch=ep, eval=ev))
            show = lambda e: f"AUC {e['auc']:.3f} 원인 " + " ".join(f"{k} {v:.3f}" for k, v in e["acc"].items())
            print(f"  [{name}] 시작값 {s + 1}/{args.seeds}: val AUC {v_auc:.3f} | 전체 {show(ev['full'])} | A=1/4 고정 {show(ev['uniform'])} (epoch {ep})", flush=True)
        rows.append(dict(name=name, runs=runs, sec=time.time() - t0))
        print(f"[{name}] {time.time() - t0:.0f}초", flush=True)

    keys = ["contrib", "loo", "colsum", "head"]
    for tag, title in (("full", "전체 모델 (학습된 그대로)"), ("uniform", "A=1/4 고정 (배포용 uniform: QK 경로 제거)")):
        print(f"\n=== 원인 센서 정확도 - {title} (이상 윈도우, 시작값 {args.seeds}회 평균±편차, cause-weight {args.cause_weight}) ===")
        print(f"  무작위 0.250 / 에너지 최대 센서(모델 없음) {energy:.3f}")
        print(f"{'구조':<15}{'Test AUC':>14}" + "".join(f"{k:>14}" for k in keys))
        for r in rows:
            line = f"{r['name']:<15}{fmt([x['eval'][tag]['auc'] for x in r['runs']]):>14}"
            for k in keys:
                vals = [x["eval"][tag]["acc"][k] for x in r["runs"] if k in x["eval"][tag]["acc"]]
                if k == "head" and args.cause_weight <= 0:
                    vals = []
                line += f"{fmt(vals):>14}"
            print(line)
    print("  contrib: 추가 곱셈 0 (센서별 부분합), loo: 머리 5회 계산, colsum: 기존 열합(A=1/4 고정에서는 불가), head: 원인 라벨로 함께 학습.")
    print("  head 열은 --cause-weight > 0 일 때만 의미가 있다. 탐지 AUC 가 다중 작업으로 떨어지는지도 같이 볼 것.")
    with open(os.path.join(args.out, "cause_results.json"), "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), bench=bench, energy=energy, rows=rows), f, ensure_ascii=False, indent=2, default=float)
    print(f"\n저장: {args.out}/cause_results.json")


if __name__ == "__main__":
    main()