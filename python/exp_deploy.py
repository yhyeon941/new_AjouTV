#!/usr/bin/env python
"""
[실험] "QK 경로로 학습하고 uniform 으로 배포" 검증 + 직접 학습한 uniform 이 왜 낮은지 분해 (exp_arch_compare.py 와 같은 폴더에 둔다)

관찰: centered_gate 로 학습한 뒤 추론 때 A 를 1/4 로 바꿔도 AUC 가 그대로(0.839 -> 0.840)인데,
      uniform 을 처음부터 직접 학습하면 0.789 에 머문다. 같은 함수족인데 학습 결과가 다르다 = 최적화 문제로 의심.

--mode deploy   1단계: --gate 구조(기본 centered_gate)로 학습, 학습 궤적(gamma, a 편차, Wq/Wk 크기) 일부 출력
                2단계: Wv, 머리 가중치를 uniform 모델로 옮김 (QK, gamma 제거) -> 그대로 평가 -> Val 로 짧게 미세조정
                보고: 전체 모델 / A=1/4 고정 / 변환 직후 / 미세조정 후 Test AUC. 최종 배포 후보는 마지막 열.
--mode sweep    uniform 을 직접 학습하되 Wv 초기 크기와 학습률을 바꿔 본다 (최적화/초기화 문제인지 확인)

사용법
  python exp_deploy.py --data dataset_t --eval-data dataset_t_hard --out deploy_t --mode deploy --seeds 5
  python exp_deploy.py --data dataset_corr --out deploy_corr --mode deploy --seeds 5
  python exp_deploy.py --data dataset_t --eval-data dataset_t_hard --out sweep_t --mode sweep --seeds 5 --epochs 150 --patience 30
  전체 일괄 실행: run_deploy_experiments.ps1
"""
import argparse
import copy
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_arch_compare as ac  # noqa: E402

eh = ac.eh


def fit(model, tr, va, args, epochs, patience, lr, start_eval=False, log=None):
    """공통 학습 루프. Val AUC 최고 상태를 복원한다. start_eval=True 면 학습 전(0 에폭) 상태도 후보에 넣는다."""
    import torch
    import torch.nn as nn

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=args.wd)
    Xtr = torch.tensor(tr["X"], dtype=torch.float32)
    ytr = torch.tensor(tr["y"], dtype=torch.float32)
    n = len(Xtr)
    best = (-1.0, None, 0)
    if start_eval:
        best = (eh.auc(va["y"], ac.predict(model, va["X"])), copy.deepcopy(model.state_dict()), 0)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            z, st = model(Xtr[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(z - 0.5, ytr[idx])
            if args.hw_penalty > 0:
                loss = loss + args.hw_penalty * sum(torch.relu(t.abs() - args.hw_limit).pow(2).mean() for t in st.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = eh.auc(va["y"], ac.predict(model, va["X"]))
        if log is not None:
            log(ep, model, v)
        if v > best[0]:
            best = (v, copy.deepcopy(model.state_dict()), ep)
        elif ep - best[2] >= patience:
            break
    model.load_state_dict(best[1])
    return best[0], best[2]


def test_auc(model, te, bench):
    return ac.metrics(ac.predict(model, te["X"]), te, bench)["auc"]


def fmt(vals):
    return f"{np.mean(vals):.3f}±{np.std(vals):.3f}"


def make_trace(va, seed_idx, args):
    """학습 궤적 출력: gamma, a 의 표준편차, Wq/Wk 크기 (앞의 --trace 개 시작값만, 3에폭마다)"""
    if seed_idx >= args.trace:
        return None

    def log(ep, model, v):
        if ep != 1 and ep % 3 != 0:
            return
        st = ac.predict(model, va["X"][:4000], want_stats=True)[1].get("a", {})
        g = float(model.gamma) if hasattr(model, "gamma") else float("nan")
        print(f"      [궤적 시작값 {seed_idx + 1}] epoch {ep:>3} val AUC {v:.3f} gamma {g:+.3f} a 표준편차 {st.get('std', float('nan')):.4f} "
              f"|Wq| {float(model.wq.norm()):.2f} |Wk| {float(model.wk.norm()):.2f} |Wv| {float(model.wv.norm()):.2f}", flush=True)
    return log


def run_deploy(tr, va, te, bench, args):
    import torch
    rows = []
    for s in range(args.seeds):
        seed = args.seed + s
        torch.manual_seed(seed)
        np.random.seed(seed)
        gate = ac.make_net(args.gate)
        v0, e0 = fit(gate, tr, va, args, args.epochs, args.patience, args.lr, log=make_trace(va, s, args))
        auc_full = test_auc(gate, te, bench)
        gate.force_uniform = True
        auc_swap = test_auc(gate, te, bench)
        val_swap = eh.auc(va["y"], ac.predict(gate, va["X"]))
        gate.force_uniform = False

        uni = ac.make_net("uniform")                                  # QK, gamma 제거: Wv 와 머리만 옮김
        with torch.no_grad():
            uni.wv.copy_(gate.wv)
            uni.wfc.copy_(gate.wfc)
            uni.b.copy_(gate.b)
        auc_conv = test_auc(uni, te, bench)
        v1, e1 = fit(uni, tr, va, args, args.ft_epochs, args.ft_patience, args.ft_lr, start_eval=True)
        auc_ft = test_auc(uni, te, bench)
        rows.append(dict(seed=seed, val_gate=v0, epoch_gate=e0, val_swap=val_swap, val_ft=v1, epoch_ft=e1,
                         auc_full=auc_full, auc_swap=auc_swap, auc_conv=auc_conv, auc_ft=auc_ft))
        print(f"  [deploy] 시작값 {s + 1}/{args.seeds}: gate val {v0:.3f} (epoch {e0}) | test: 전체 {auc_full:.3f} / A=1/4 {auc_swap:.3f} / "
              f"uniform 변환 {auc_conv:.3f} / 미세조정 후 {auc_ft:.3f} (val {v1:.3f}, epoch {e1})", flush=True)
    print(f"\n=== 배포 검증 ({args.gate} 로 학습 -> uniform 으로 변환), 시작값 {args.seeds}회 평균±편차 ===")
    for key, label in (("auc_full", f"전체 모델 ({args.gate}, QK 경로 있음)"), ("auc_swap", "A=1/4 로 고정(추론 때만 교체)"),
                       ("auc_conv", "uniform 모델로 변환 직후 (위와 같아야 함: 변환 검증)"), ("auc_ft", "변환 후 Val 로 미세조정 (최종 배포 후보)")):
        print(f"  {label:<48} Test AUC {fmt([r[key] for r in rows])}")
    print("  참고: 직접 학습한 uniform(exp_arch_compare)은 t_hard 0.789, corr 0.957. 변환 직후 값이 교체 값과 다르면 변환 코드 확인.")
    print("  배포 구조 비용: 곱셈 96 (센서 평균을 먼저 내면 약 48), ROM 0, 파라미터 33.")
    return rows


def run_sweep(tr, va, te, bench, args):
    import torch
    scales = [float(x) for x in args.scales.split(",")]
    lrs = [float(x) for x in args.lrs.split(",")]
    rows = []
    for scale, lr in itertools.product(scales, lrs):
        t0 = time.time()
        res = []
        for s in range(args.seeds):
            seed = args.seed + s
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = ac.make_net("uniform")
            with torch.no_grad():
                m.wv.mul_(scale / 0.3)                                # 기본 초기 크기는 0.3
            v, e = fit(m, tr, va, args, args.epochs, args.patience, lr)
            a = test_auc(m, te, bench)
            res.append(dict(seed=seed, val=v, epoch=e, test=a))
            print(f"  [uniform wv초기={scale} lr={lr}] 시작값 {s + 1}/{args.seeds}: val {v:.3f} test {a:.3f} (epoch {e})", flush=True)
        rows.append(dict(scale=scale, lr=lr, runs=res, sec=time.time() - t0))
    print(f"\n=== uniform 직접 학습 분해 (시작값 {args.seeds}회 평균±편차, 최대 {args.epochs} 에폭) ===")
    print(f"{'Wv 초기 크기':>12}{'학습률':>9}{'Val AUC':>14}{'Test AUC':>14}{'평균 epoch':>12}")
    for r in rows:
        print(f"{r['scale']:>12}{r['lr']:>9}{fmt([x['val'] for x in r['runs']]):>14}{fmt([x['test'] for x in r['runs']]):>14}"
              f"{np.mean([x['epoch'] for x in r['runs']]):>12.0f}")
    print("  기준: 기본값(0.3, 0.003)이 0.789(60에폭)/0.805(200에폭). 다른 설정이 0.84 근처로 오르면 최적화/초기화 문제로 확정.")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_corr")
    ap.add_argument("--eval-data", default=None)
    ap.add_argument("--out", default="deploy_out")
    ap.add_argument("--mode", choices=["deploy", "sweep"], default="deploy")
    ap.add_argument("--gate", default="centered_gate", help="deploy 1단계 구조 (centered_gate, uniform_gate 등)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hw-penalty", type=float, default=0.1)
    ap.add_argument("--hw-limit", type=float, default=64.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ft-epochs", type=int, default=40)
    ap.add_argument("--ft-patience", type=int, default=10)
    ap.add_argument("--ft-lr", type=float, default=1e-3)
    ap.add_argument("--trace", type=int, default=2, help="deploy: 학습 궤적을 출력할 시작값 개수")
    ap.add_argument("--scales", default="0.3,1.0", help="sweep: Wv 초기 크기")
    ap.add_argument("--lrs", default="0.003,0.01", help="sweep: 학습률")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    os.makedirs(args.out, exist_ok=True)
    if args.gate not in ac.STRUCTS or ac.STRUCTS[args.gate]["front"] != "attn":
        raise SystemExit(f"--gate 는 attn 계열 구조여야 한다: {args.gate}")
    tr, va = eh.load_split(args.data, "train"), eh.load_split(args.data, "val")
    te = eh.load_split(args.eval_data or args.data, "test")
    bench = "corr" if "maha" in te else "t"
    print(f"벤치마크 유형: {bench}  모드 {args.mode}  학습 {len(tr['y']):,} / 검증 {len(va['y']):,} / 평가 {len(te['y']):,}")
    rows = run_deploy(tr, va, te, bench, args) if args.mode == "deploy" else run_sweep(tr, va, te, bench, args)
    with open(os.path.join(args.out, f"{args.mode}_results.json"), "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), bench=bench, rows=rows), f, ensure_ascii=False, indent=2, default=float)
    print(f"\n저장: {args.out}/{args.mode}_results.json")


if __name__ == "__main__":
    main()