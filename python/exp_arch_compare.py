#!/usr/bin/env python
"""
[실험] Softmax 대체 구조 비교 (교수님 피드백 반영, 소프트웨어 FP32 전용)

같은 데이터, 같은 학습 설정, 같은 헤드(제곱 머리)로 '센서 간 관계를 계산하는 앞단'만 바꿔서 비교한다.
기존 가중치를 재사용하지 않고 구조마다 처음부터 재학습한다 (Softmax를 바꾸면 다른 모델이기 때문).

구조
  softmax    기존: A = softmax(QK^T/2), O = A V, F = O + X, z = sum w F^2 + b            (기준, RTL 구조)
  nosoft     비정규화: A = QK^T/2 (softmax 없음), 나머지 동일                              (exp/역수 ROM 없음)
  relu       ReLU(QK^T/2) * 2^-k (k=2, 상수 시프트)                                      (ROM, 나눗셈 없음)
  relu_pow2  ReLU 후 행 합을 2의 거듭제곱으로 근사해 정규화 (선두 1 검출 + 시프트)           (ROM, 나눗셈 없음)
  uniform    균등 1/4: Q, K, score, softmax 모두 생략. O = (V 의 센서 평균), F = O + X
  uniform_plus  A = 1/4 + S (균등 기준선 + 입력 의존 편차만 선형으로 더함, exp/나눗셈 없음)
  uniform_gate  A = 1/4 + gamma*S, gamma 는 학습 파라미터이고 0 에서 시작 (처음에는 정확히 uniform 과 같고, 편차가 도움이 될 때만 커짐)
  centered   A = 1/4 (1 + S - 행평균(S)). softmax 를 0 근처에서 1차 근사한 식. 행합이 정확히 1, exp/나눗셈/ROM 없음
  centered_gate  A = 1/4 + gamma (S - 행평균(S)), gamma 0 에서 시작. 행합 1 유지 + 처음엔 정확히 uniform
  cg_dk2 / cg_dk1 / cg_dk2_tied / cg_dk1_tied   centered_gate 에서 QK 를 줄인 attention: 키 차원 d_k 를 4 -> 2 또는 1 로, tied 는 Wq=Wk 공유.
             attention 구조(Q, K, score, 정규화, AV)는 유지하면서 곱셈을 줄이는 FPGA 친화 변형
  softmax_L2 softmax attention 2층 (각 층 잔차 연결). '단일층이라서 QK 가 안 쓰이는가' 확인용 (HW 후보 아님)
  relu_div   ReLU 후 정확한 나눗셈으로 행 정규화 (relu_pow2 의 2^n 근사 손실을 분리하기 위한 상한 비교용, HW 후보 아님)
  pair_dot   센서쌍 내적 G = X X^T / 4 (10개), 정상 관계 mu 에서 이탈한 정도 z = sum w (G-mu)^2 + b
  pair_diff  센서쌍 차이 d = x_i - x_j (6쌍 x 4시점 = 24개), z = sum w d^2 + b
  raw_square 대조군: 센서 간 섞기 없이 z = sum w X^2 + b

출력
  - 구조별 Test AUC (+ 시작값 N회 평균/표준편차: 차이가 시작값 편차 안이면 '차이 없음'으로 봐야 함)
  - 탐지율(TPR)/오경보율(FPR): 학습 기준 임계값 0.5 와, Val 에서 고른 Youden 임계값 두 가지
  - 하드웨어 비용(곱셈 횟수, ROM 비트, 파라미터) - 해석적 계산
  - 단계별 값 범위(최대 |값|, 99.9 백분위) - Q8.8(약 +-128) 및 내부 비트 폭 결정용
  - 4번 표: 학습된 attention 구조의 A 를 추론 때만 1/4 로 강제 교체했을 때 Test AUC (편차를 실제로 쓰는지)
  - 어텐션 가중치 분포(a, 2층이면 a2 도): 평균/표준편차/균등 근처 비율/음수 비율

사용법 (python 폴더에서, exp_head.py / make_dataset_corr.py 와 같은 폴더에 둔다)
  python exp_arch_compare.py --data dataset_t --eval-data dataset_t_hard --out arch_out_t
  python exp_arch_compare.py --data dataset_corr --out arch_out_corr
  python exp_arch_compare.py --selftest            (합성 stand-in 데이터로 코드 동작만 확인. 실제 결과 아님)
  --only softmax,uniform  일부만, --seeds 5  시작값 횟수
  python exp_arch_compare.py --data dataset_t --eval-data dataset_t_hard --out arch_out_t_seeds --only softmax,uniform --seeds 10
  python exp_arch_compare.py --data dataset_t --eval-data dataset_t_hard --out arch_out_t_plus --only softmax,uniform,uniform_plus,relu_div --seeds 5
  (두 번째와 같은 명령을 --data dataset_corr (--eval-data 없이) 로도 실행)
  전체 일괄 실행: run_all_experiments.ps1

필요 패키지: numpy, scikit-learn, torch
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_head as eh  # noqa: E402
import make_dataset_corr as mdc  # noqa: E402

RELU_K = 2   # relu 구조의 상수 시프트 (A = ReLU(S) >> k)

STRUCTS = {
    "softmax":    dict(front="attn", norm="softmax",   label="기존: softmax(QK^T/2) V + 잔차 + 제곱"),
    "nosoft":     dict(front="attn", norm="none",      label="비정규화: (QK^T/2) V, softmax 없음"),
    "relu":       dict(front="attn", norm="relu",      label=f"ReLU(QK^T/2) >> {RELU_K}, 상수 시프트"),
    "relu_pow2":  dict(front="attn", norm="relu_pow2", label="ReLU 후 행 합을 2^n 으로 정규화(시프트)"),
    "uniform":    dict(front="uniform",                label="균등 1/4 (Q,K,score,softmax 생략)"),
    "uniform_plus": dict(front="attn", norm="uniform_plus", label="A = 1/4 + S (균등 기준선 + 입력 의존 편차)"),
    "uniform_gate": dict(front="attn", norm="uniform_gate", label="A = 1/4 + gamma*S (gamma 학습, 0에서 시작)"),
    "centered":   dict(front="attn", norm="centered",  label="A = 1/4(1+S-행평균(S)) (softmax 1차 근사, 행합 1)"),
    "centered_gate": dict(front="attn", norm="centered_gate", label="A = 1/4 + gamma(S-행평균(S)) (행합 1, gamma 0에서 시작)"),
    "cg_dk2":     dict(front="attn", norm="centered_gate", dk=2, label="centered_gate, 키 차원 2"),
    "cg_dk1":     dict(front="attn", norm="centered_gate", dk=1, label="centered_gate, 키 차원 1 (score = 외적)"),
    "cg_dk2_tied": dict(front="attn", norm="centered_gate", dk=2, tie=True, label="centered_gate, 키 차원 2, Wq=Wk 공유"),
    "cg_dk1_tied": dict(front="attn", norm="centered_gate", dk=1, tie=True, label="centered_gate, 키 차원 1, Wq=Wk 공유"),
    "sm_dk2":     dict(front="attn", norm="softmax", dk=2, label="softmax, 키 차원 2 (Taylor 와 같은 d_k 로 비교하기 위한 대조군)"),
    "softmax_L2": dict(front="attn2", norm="softmax",  label="softmax attention 2층 (비교용, HW 후보 아님)"),
    "relu_div":   dict(front="attn", norm="relu_div",  label="ReLU 후 정확한 나눗셈 정규화 (비교용 상한)"),
    "pair_dot":   dict(front="pair_dot",               label="센서쌍 내적, 정상 관계 이탈 (G-mu)^2"),
    "pair_diff":  dict(front="pair_diff",              label="센서쌍 차이 d^2 (6쌍 x 4시점)"),
    "raw_square": dict(front="raw",                    label="대조군: X^2 머리만"),
}
DEFAULT_ORDER = ["softmax", "nosoft", "relu", "relu_div", "relu_pow2", "uniform", "uniform_plus", "uniform_gate", "centered", "centered_gate", "pair_dot", "pair_diff", "raw_square", "softmax_L2"]
ROM_BITS_SOFTMAX = 256 * 16 + 1025 * 16     # exp_rom 256x16b + inv_rom 1025x16b (현재 RTL)


def hw_cost(name):
    """해석적 비용. 곱셈은 16x16 곱 기준 횟수, 합/비교/시프트는 제외. 모든 구조의 머리(제곱+가중치 곱)를 포함한다."""
    if name == "sm_dk2":
        dk = 2
        qk = 16 * dk * 3
        return dict(mult=qk + 64 + 64 + 32 + 16, rom=ROM_BITS_SOFTMAX, params=4 * dk * 2 + 16 + 17,
                    note="softmax(exp/역수 ROM) + Q/K 차원 2. 비교용")
    if name.startswith("cg_"):                       # centered_gate 축소형: Q 16dk + K 16dk(공유면 0) + score 16dk + V 64 + AV 64 + 머리 32
        dk = STRUCTS[name].get("dk", 4)
        tie = STRUCTS[name].get("tie", False)
        qk = 16 * dk + (0 if tie else 16 * dk) + 16 * dk
        return dict(mult=qk + 64 + 64 + 32, rom=0, params=4 * dk * (1 if tie else 2) + 16 + 17 + 1,
                    note=f"Q/K 차원 {dk}{', Wq=Wk 공유' if tie else ''}: QK 계열 {qk} + V 64 + AV 64 + 머리 32. exp/나눗셈/ROM 없음")
    c = dict(
        softmax=dict(mult=192 + 64 + 16 + 64 + 32, rom=ROM_BITS_SOFTMAX, params=48 + 17, note="QKV 192, score 64, 정규화 16, AV 64, 머리 32"),
        nosoft=dict(mult=192 + 64 + 64 + 32, rom=0, params=48 + 17, note="QKV 192, score 64, AV 64, 머리 32"),
        relu=dict(mult=192 + 64 + 64 + 32, rom=0, params=48 + 17, note="비교기 16 + 시프트 추가"),
        relu_pow2=dict(mult=192 + 64 + 64 + 32, rom=0, params=48 + 17, note="선두 1 검출 + 배럴 시프터 4행"),
        uniform_plus=dict(mult=192 + 64 + 64 + 32, rom=0, params=48 + 17, note="QKV 192, score 64, AV 64, 머리 32, 덧셈 16 (exp/나눗셈 없음)"),
        uniform_gate=dict(mult=192 + 64 + 64 + 32, rom=0, params=48 + 17 + 1, note="gamma 는 학습 후 Wq/Wk 에 흡수 가능 -> 추가 곱셈 없음"),
        centered=dict(mult=192 + 64 + 64 + 32, rom=0, params=48 + 17, note="행 평균(덧셈+시프트)을 빼서 A=1/4(1+S-평균). 행합 정확히 1, exp/나눗셈 없음"),
        centered_gate=dict(mult=192 + 64 + 64 + 32, rom=0, params=48 + 17 + 1, note="gamma 는 학습 후 Wq/Wk 에 흡수 가능. 행합 1 유지"),
        softmax_L2=dict(mult=2 * (192 + 64 + 16 + 64) + 32, rom=ROM_BITS_SOFTMAX, params=2 * 48 + 17, note="softmax 2층 (ROM 은 공유 가정). 비교용"),
        relu_div=dict(mult=192 + 64 + 64 + 32 + 16, rom=0, params=48 + 17, note="행 정규화 나눗셈 필요(역수 ROM 또는 나눗셈기). 상한 비교용"),
        uniform=dict(mult=64 + 32, rom=0, params=16 + 17, note="V 64, 머리 32, 센서 평균은 덧셈+시프트"),
        pair_dot=dict(mult=40 + 20, rom=0, params=10 + 10 + 1, note="내적 10쌍 x 4, 머리 20"),
        pair_diff=dict(mult=0 + 48, rom=0, params=24 + 1, note="차이는 뺄셈 24, 머리 48"),
        raw_square=dict(mult=32, rom=0, params=17, note="머리 32"),
    )[name]
    return c


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
def make_net(name):
    import torch
    import torch.nn as nn

    spec = STRUCTS[name]
    front = spec["front"]
    dk = spec.get("dk", 4)                                     # Q/K 차원 (기본 4)
    tie = spec.get("tie", False)                               # True 면 Wk = Wq
    iu, ju = np.triu_indices(4)                                # 대각 포함 10개 (i <= j)
    pi, pj = np.triu_indices(4, k=1)                           # 6개 쌍 (i < j)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.force_uniform = False                         # True 면 추론 때 A 를 1/4 로 강제 (4번 표 실험)
            if front in ("attn", "attn2"):
                self.wq = nn.Parameter(torch.randn(4, dk) * 0.3)
                if not tie:
                    self.wk = nn.Parameter(torch.randn(4, dk) * 0.3)
                self.wv = nn.Parameter(torch.randn(4, 4) * 0.3)
                if spec.get("norm") in ("uniform_gate", "centered_gate"):
                    self.gamma = nn.Parameter(torch.zeros(()))   # 0 에서 시작: 처음에는 정확히 균등 구조
                if front == "attn2":
                    self.wq2 = nn.Parameter(torch.randn(4, 4) * 0.3)
                    self.wk2 = nn.Parameter(torch.randn(4, 4) * 0.3)
                    self.wv2 = nn.Parameter(torch.randn(4, 4) * 0.3)
            elif front == "uniform":
                self.wv = nn.Parameter(torch.randn(4, 4) * 0.3)
            nf = {"attn": 16, "attn2": 16, "uniform": 16, "raw": 16, "pair_dot": 10, "pair_diff": 24}[front]
            if front == "pair_dot":
                self.mu = nn.Parameter(torch.zeros(10))
            self.wfc = nn.Parameter(torch.randn(nf) * 0.1)
            self.b = nn.Parameter(torch.zeros(()))

        def forward(self, x):                                  # x: (B, 4 센서, 4 시간)
            st = {}
            B = x.shape[0]
            if front in ("attn", "attn2"):
                q, k, v = x @ self.wq, x @ (self.wq if tie else self.wk), x @ self.wv
                s = (q @ k.transpose(1, 2)) / 2.0              # RTL: >>> 1
                nm = spec["norm"]
                if nm == "softmax":
                    a = torch.softmax(s, dim=-1)
                elif nm == "none":
                    a = s
                elif nm == "relu":
                    a = torch.relu(s) * (2.0 ** -RELU_K)
                elif nm == "uniform_plus":
                    a = 0.25 + s                               # 균등 기준선 + 입력 의존 편차 (exp, 나눗셈 없음)
                elif nm == "uniform_gate":
                    a = 0.25 + self.gamma * s                  # 편차의 크기를 학습: 처음엔 균등, 도움이 되면 커짐
                elif nm == "centered":
                    a = 0.25 * (1.0 + s - s.mean(dim=-1, keepdim=True))        # softmax 의 1차 근사. 행합 = 1 (음수 가능)
                elif nm == "centered_gate":
                    a = 0.25 + self.gamma * (s - s.mean(dim=-1, keepdim=True))  # 행합 = 1 유지, gamma=0 이면 균등
                elif nm == "relu_div":
                    r = torch.relu(s) + 1e-3                   # 0 행이면 균등(1/4)으로 떨어지게 함
                    a = r / r.sum(-1, keepdim=True)            # 정확한 정규화 (비교용 상한)
                else:                                          # relu_pow2: 행 합을 2^round(log2) 로 근사 (STE)
                    r = torch.relu(s)
                    p = torch.log2(r.sum(-1, keepdim=True) + 1e-3)
                    pq = p + (torch.round(p) - p).detach()
                    a = r / (2.0 ** pq)
                if self.force_uniform:
                    a = torch.full_like(a, 0.25)
                o = a @ v
                if front == "attn2":                           # 2층: 1층 출력(h = O + X)을 다시 attention 입력으로
                    h = o + x
                    q2, k2, v2 = h @ self.wq2, h @ self.wk2, h @ self.wv2
                    s2 = (q2 @ k2.transpose(1, 2)) / 2.0
                    a2 = torch.softmax(s2, dim=-1)
                    if self.force_uniform:
                        a2 = torch.full_like(a2, 0.25)
                    o2 = a2 @ v2
                    f = (o2 + h).reshape(B, 16)
                    st.update(q=q, k=k, v=v, s=s, a=a, o=o, s2=s2, a2=a2, v2=v2, h=h)
                else:
                    f = (o + x).reshape(B, 16)
                    st.update(q=q, k=k, v=v, s=s, a=a, o=o)
            elif front == "uniform":
                v = x @ self.wv
                o = v.mean(dim=1, keepdim=True).expand_as(v)   # 균등 1/4 : 모든 행에 같은 평균 문맥
                f = (o + x).reshape(B, 16)
                st.update(v=v, o=o)
            elif front == "raw":
                f = x.reshape(B, 16)
            elif front == "pair_dot":
                g = (x @ x.transpose(1, 2)) / 4.0              # 시간 평균 내적 (시프트 2)
                gv = g[:, iu, ju]
                f = gv - self.mu
                st.update(g=gv)
            else:                                              # pair_diff
                d = x[:, pi, :] - x[:, pj, :]
                f = d.reshape(B, 24)
                st.update(d=f)
            sq = f ** 2
            z = sq @ self.wfc + self.b
            st.update(f=f, sq=sq, z=z)
            return z, st

    return Net()


def predict(model, X, batch=4096, want_stats=False):
    import torch
    model.eval()
    zs, vals = [], {}
    with torch.no_grad():
        for i in range(0, len(X), batch):
            z, st = model(torch.tensor(X[i:i + batch], dtype=torch.float32))
            zs.append(z.cpu().numpy())
            if want_stats:
                for k, t in st.items():
                    vals.setdefault(k, []).append(t.reshape(-1).cpu().numpy())
    z = np.concatenate(zs).astype(np.float64)
    if not want_stats:
        return z
    stats = {}
    for k, v in vals.items():
        v = np.concatenate(v)
        stats[k] = dict(max_abs=float(np.abs(v).max()), p999_abs=float(np.quantile(np.abs(v), 0.999)),
                        min=float(v.min()), max=float(v.max()))
        if k in ("a", "a2"):                                   # 어텐션 가중치가 균등(0.25)에서 얼마나 벗어나는지
            stats[k].update(mean=float(v.mean()), std=float(v.std()), p01=float(np.quantile(v, 0.01)),
                            p99=float(np.quantile(v, 0.99)), dev_mean=float(np.abs(v - 0.25).mean()),
                            near_uniform=float((np.abs(v - 0.25) < 0.02).mean()), neg=float((v < 0).mean()),
                            delta_p99=float(np.quantile(np.abs(4 * v - 1), 0.99)),      # delta = 4a-1 (a = 1/4 (1+delta), Taylor 의 편차)
                            delta_max=float(np.abs(4 * v - 1).max()),
                            frac_beyond_safe=float((np.abs(4 * v - 1) > 0.49).mean()))   # taylor_fidelity.py 의 안전 한계 0.49
    return z, stats


def train_one(name, tr, va, args, seed):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_net(name)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    Xtr = torch.tensor(tr["X"], dtype=torch.float32)
    ytr = torch.tensor(tr["y"], dtype=torch.float32)
    n = len(Xtr)
    best = (-1.0, None, 0)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            z, st = model(Xtr[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(z - 0.5, ytr[idx])
            if args.hw_penalty > 0:       # Q8.8 은 약 +-128. 중간값이 hw_limit 를 넘으면 wrap 위험이라 억제
                loss = loss + args.hw_penalty * sum(torch.relu(t.abs() - args.hw_limit).pow(2).mean() for t in st.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = eh.auc(va["y"], predict(model, va["X"]))
        if v > best[0]:
            best = (v, copy.deepcopy(model.state_dict()), ep)
        elif ep - best[2] >= args.patience:
            break
    model.load_state_dict(best[1])
    return model, best[0], best[2]


def youden(z, y):
    cand = np.unique(np.quantile(z, np.linspace(0, 1, 501)))
    j = [float((z[y == 1] > t).mean() - (z[y == 0] > t).mean()) for t in cand]
    return float(cand[int(np.argmax(j))])


def rates(z, y, thr):
    return dict(thr=float(thr), tpr=float((z[y == 1] > thr).mean()), fpr=float((z[y == 0] > thr).mean()))


def metrics(z, d, bench):
    if bench == "corr":
        r = mdc.report_scores(d, z)
        return dict(auc=r["all"], detail={k: v for k, v in r.items() if k != "all"})
    r = eh.evaluate(z, d)
    return dict(auc=r["auc"], detail={k: v for k, v in r.items() if k != "auc"})


# ---------------------------------------------------------------------------
def run(names, tr, va, te, args, bench):
    rows = []
    for name in names:
        t0 = time.time()
        runs = []
        for s in range(args.seeds):
            model, v_auc, ep = train_one(name, tr, va, args, args.seed + s)
            zt = predict(model, te["X"])
            swap = None
            if STRUCTS[name]["front"] in ("attn", "attn2"):        # 학습된 모델에서 추론 때만 A 를 1/4 로 교체
                model.force_uniform = True
                swap = metrics(predict(model, te["X"]), te, bench)["auc"]
                model.force_uniform = False
            runs.append(dict(seed=args.seed + s, val_auc=v_auc, epoch=ep, test=metrics(zt, te, bench), model=model, swap_auc=swap))
            tail = f"  | A->1/4 교체 시 {swap:.3f}" if swap is not None else ""
            print(f"  [{name}] 시작값 {s + 1}/{args.seeds}: val AUC {v_auc:.3f} test AUC {runs[-1]['test']['auc']:.3f} (epoch {ep}){tail}", flush=True)
        best = max(runs, key=lambda r: r["val_auc"])
        zt, stats = predict(best["model"], te["X"], want_stats=True)
        zv = predict(best["model"], va["X"])
        aucs = np.array([r["test"]["auc"] for r in runs])
        rows.append(dict(name=name, label=STRUCTS[name]["label"], hw=hw_cost(name), val_auc=best["val_auc"],
                         test=best["test"], auc_mean=float(aucs.mean()), auc_std=float(aucs.std()), auc_all=aucs.tolist(),
                         rate_fixed=rates(zt, te["y"], 0.5), rate_youden=rates(zt, te["y"], youden(zv, va["y"])),
                         stages=stats, sec=time.time() - t0,
                         swap_all=[r["swap_auc"] for r in runs if r["swap_auc"] is not None]))
        print(f"[{name}] Test AUC {best['test']['auc']:.3f} (시작값 평균 {aucs.mean():.3f} +- {aucs.std():.3f})  {time.time() - t0:.0f}초", flush=True)
    return rows


def print_report(rows, bench):
    base = next((r for r in rows if r["name"] == "softmax"), None)
    print("\n=== 1. 이상 탐지 성능 (Test; 모델 선택은 Val AUC 로만) ===")
    print(f"{'구조':<12}{'Test AUC':>9}{'평균':>8}{'편차':>7}{'dAUC':>8}   TPR/FPR@0.5   TPR/FPR@Youden")
    for r in rows:
        d = f"{r['test']['auc'] - base['test']['auc']:+.3f}" if base else "-"
        a, b = r["rate_fixed"], r["rate_youden"]
        print(f"{r['name']:<12}{r['test']['auc']:>9.3f}{r['auc_mean']:>8.3f}{r['auc_std']:>7.3f}{d:>8}   "
              f"{a['tpr']:.3f}/{a['fpr']:.3f}    {b['tpr']:.3f}/{b['fpr']:.3f} (thr {b['thr']:.2f})")
    print("  dAUC 가 시작값 편차(편차 열)의 2배 안이면 기준과 차이가 있다고 말할 수 없다.")
    keys = list(rows[0]["test"]["detail"].keys())
    print("\n  세부 AUC: " + ", ".join(keys))
    for r in rows:
        print(f"  {r['name']:<12}" + "  ".join(f"{k} {r['test']['detail'][k]:.3f}" for k in keys))
    print("\n=== 2. 하드웨어 비용 (해석적) ===")
    print("  곱셈 = 윈도우 1개당 곱셈 '연산 횟수'. 실제 곱셈기(DSP) 개수가 아니다: RTL 은 같은 곱셈기를 여러 클록에 재사용한다(1/2/4개 구조는 별도 설계).")
    print(f"{'구조':<12}{'곱셈':>6}{'ROM bit':>9}{'파라미터':>8}  비고")
    for r in rows:
        h = r["hw"]
        print(f"{r['name']:<12}{h['mult']:>6}{h['rom']:>9}{h['params']:>8}  {h['note']}")
    print("\n=== 3. 단계별 값 범위 (Test, FP32; 최대 |값| / 99.9% |값|) ===")
    for r in rows:
        print(f"[{r['name']}] " + ", ".join(f"{k} {v['max_abs']:.1f}/{v['p999_abs']:.1f}" for k, v in r["stages"].items()))
    print("\n  어텐션 가중치 a 분포 (Test 전체 원소; 완전 균등이면 평균 0.25, 편차 0). 2층 구조는 a2 도 출력:")
    for r in rows:
        for key in ("a", "a2"):
            a = r["stages"].get(key)
            if a and "mean" in a:
                print(f"  [{r['name']}:{key}] 평균 {a['mean']:.3f} 표준편차 {a['std']:.3f} 1~99% [{a['p01']:.3f}, {a['p99']:.3f}] "
                      f"평균|a-0.25| {a['dev_mean']:.3f} |a-0.25|<0.02 비율 {a['near_uniform']:.1%} 음수 {a['neg']:.1%} "
                      f"| delta=4a-1: 99% {a['delta_p99']:.3f} 최대 {a['delta_max']:.3f} 안전한계(0.49) 초과 {a['frac_beyond_safe']:.1%}")
    print("  Q8.8 은 약 +-128, 곱 32비트(Q16.16), 4개 누적 34비트. 최대 |값| 이 128 에 가까우면 포화/비트 폭 확대 필요.")
    sw = [r for r in rows if r.get("swap_all")]
    if sw:
        print("\n=== 4. 추론 때만 A 를 1/4 로 강제 교체 (학습된 모델 그대로, 시작값 평균 Test AUC) ===")
        print("  하락이 크면 입력 의존 편차를 실제로 쓰고 있다는 뜻. 다만 다른 가중치가 그 편차에 맞춰 학습됐을 수 있어 보조 증거로만 본다.")
        print(f"{'구조':<15}{'원래':>8}{'교체':>8}{'차이':>8}")
        for r in sw:
            sm = float(np.mean(r["swap_all"]))
            print(f"{r['name']:<15}{r['auc_mean']:>8.3f}{sm:>8.3f}{sm - r['auc_mean']:>+8.3f}")


# ---------------------------------------------------------------------------
# --selftest : 합성 stand-in 데이터 (실제 PHM 데이터가 아님. 코드 동작 확인용)
# ---------------------------------------------------------------------------
def synth_dataset(out, n=12000, seed=0):
    rng = np.random.default_rng(seed)
    L = np.array([[1.0, 0.25], [0.9, -0.2], [0.15, 1.0], [0.25, 0.9]])

    def normals(m):
        f = np.zeros((m, 2, 4))
        f[:, :, 0] = rng.normal(size=(m, 2))
        for t in range(1, 4):
            f[:, :, t] = 0.8 * f[:, :, t - 1] + 0.6 * rng.normal(size=(m, 2))
        return (np.einsum("sf,mft->mst", L, f) + 0.35 * rng.normal(size=(m, 4, 4))).astype(np.float32)

    raw = {s: normals(n) for s in ("train", "val", "test")}
    allx = raw["train"]
    flat = np.transpose(allx, (1, 0, 2)).reshape(4, -1)
    mean, std = flat.mean(1), flat.std(1)
    lo, hi = np.percentile(flat, 0.1, axis=1), np.percentile(flat, 99.9, axis=1)
    info = mdc.pair_structure(allx)
    pair_ok = np.array([p for p, d_ in enumerate(info) if abs(d_["rho"]) >= 0.5])
    os.makedirs(out, exist_ok=True)
    for s, Xs in raw.items():
        h = len(Xs) // 2
        Xn, Xa = Xs[:h].copy(), Xs[h:]
        nb = int(0.3 * len(Xn))
        atn = np.full(len(Xn), -1, np.int64)
        Xb, pb, cb, eb, mb, okb = mdc.make_shifted(Xn[:nb], info, pair_ok, rng, "major", 0.5, 2.5, lo, hi, std)
        sel = np.flatnonzero(okb)
        Xn[sel] = Xb[sel]
        atn[sel] = -2
        Xa2, pa, ca, ea, ma, oka = mdc.make_shifted(Xa, info, pair_ok, rng, "minor", 2.0, 5.0, lo, hi, std)
        Xa2, ca, ma = Xa2[oka], ca[oka], ma[oka]
        Xr = np.concatenate([Xn, Xa2])
        y = np.r_[np.zeros(len(Xn)), np.ones(len(Xa2))].astype(np.int64)
        at = np.r_[atn, np.zeros(len(Xa2), np.int64)]
        cs = np.r_[np.full(len(Xn), -1), ca].astype(np.int64)
        mg = np.r_[np.zeros(len(Xn)), ma].astype(np.float32)
        o = rng.permutation(len(Xr))
        X = ((Xr[o] - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
        np.savez_compressed(os.path.join(out, f"dataset_{s}.npz"), X=X, y=y[o], cause=cs[o], atype=at[o], maha=mg[o])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_corr")
    ap.add_argument("--eval-data", default=None)
    ap.add_argument("--out", default="arch_out")
    ap.add_argument("--only", default=None, help="쉼표로 구분. 가능: " + ",".join(STRUCTS))
    ap.add_argument("--seeds", type=int, default=3, help="구조마다 서로 다른 시작값으로 N번 학습")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--hw-penalty", type=float, default=0.1)
    ap.add_argument("--hw-limit", type=float, default=64.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    if args.selftest:
        args.data, args.eval_data, args.out = "selftest_data", None, "selftest_out"
        synth_dataset(args.data)
        print("[selftest] 합성 stand-in 데이터 생성 (실제 PHM 데이터가 아니므로 이 결과를 보고서에 쓰면 안 된다)")
    os.makedirs(args.out, exist_ok=True)
    names = [s.strip() for s in args.only.split(",")] if args.only else DEFAULT_ORDER
    for nm in names:
        if nm not in STRUCTS:
            raise SystemExit(f"알 수 없는 구조 {nm}. 가능: {', '.join(STRUCTS)}")
    tr, va = eh.load_split(args.data, "train"), eh.load_split(args.data, "val")
    te = eh.load_split(args.eval_data or args.data, "test")
    bench = "corr" if "maha" in te else "t"
    print(f"벤치마크 유형: {bench}  학습 {len(tr['y']):,} / 검증 {len(va['y']):,} / 평가 {len(te['y']):,}  구조 {len(names)}개 x 시작값 {args.seeds}회")
    rows = run(names, tr, va, te, args, bench)
    print_report(rows, bench)
    with open(os.path.join(args.out, "arch_compare_results.json"), "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), bench=bench, rows=rows), f, ensure_ascii=False, indent=2, default=float)
    print(f"\n저장: {args.out}/arch_compare_results.json")


if __name__ == "__main__":
    main()