#!/usr/bin/env python
"""
[분석 C] '파트너 선택'이 필요한 합성 데이터셋 생성기 (모드 의존 센서 관계)

왜 필요한가
  기존 dataset_corr 은 '센서 간 관계'가 있지만, 한 가지 고정된 관계(공분산 구조)를 벗어나는 이상이라서
  센서 평균 섞기(uniform) 같은 전역 2차 형태로도 풀린다. 그래서 어텐션이 거의 균등(≈1/4)이어도 점수가 나온다.
  여기서는 '어느 센서가 어느 센서와 묶이는지'가 윈도우마다 달라지게 만들어서, 입력에 따라 파트너를 골라야만 풀리게 한다.
  (실제 공정에 이런 구조가 있다는 주장이 아니라, 어텐션이 정말 필요한 경우 Taylor 근사가 얼마나 손해인지 재는 상한 시험이다.)

생성 규칙 (센서 4개 x 시간 4개)
  정상 윈도우: 모드 m 을 무작위로 뽑는다. 모드마다 센서가 2쌍으로 묶인다.
      모드 0: (0,1)(2,3)   모드 1: (0,2)(1,3)   모드 2: (0,3)(1,2)
    각 쌍은 같은 잠재 신호 f(t) (AR(1), 단위 분산)를 공유한다: x_a = f + eps*n1, x_b = f + eps*n2.
  이상 윈도우: 정상과 같이 만든 뒤, 한 쌍의 한 센서를 '관계만' 끊는다.
      x_b' = sqrt(1-lam^2) f + lam g  (g 는 독립 잠재 신호, lam 은 끊는 정도). 센서별 평균/분산은 정상과 같다.
  -> 센서별 통계(분산, 범위)로는 정상과 이상을 구분할 수 없고, '이 윈도우에서 누구와 묶였는지'를 알아야 한다.
  --modes 1 이면 모드 0 하나만 쓴다 (고정된 관계: 파트너 선택이 필요 없는 대조군, 센서 섞기만으로 풀려야 함).
  --modes 3 이면 위 3개 모드를 섞는다 (파트너 선택 필요).

저장: dataset_{train,val,test}.npz  (X: (N,4,4) 센서 x 시간, y, cause, atype(-1 정상/0 이상), maha = 끊는 강도 lam/eps, mode)
      기존 exp_arch_compare.py 가 그대로 읽는다 ('maha' 키가 있어 corr 형 보고서로 출력).

참고 기준선(학습 없음, Test)
  oracle   : 모드를 아는 검출기. min_m sum_{(a,b) in 모드 m} |x_a - x_b|^2  (해가 존재하는지 확인용 상한)
  maha     : Train 정상으로 피팅한 마할라노비스 (센서 간 전역 2차 형태가 얼마나 푸는지)
  var_sum  : 센서별 제곱합 (센서별 통계만 봤을 때: 0.5 근처여야 설계대로)

사용법
  python make_dataset_mode.py --modes 3 --out dataset_mode3
  python make_dataset_mode.py --modes 1 --out dataset_mode1
필요 패키지: numpy, scikit-learn
"""
import argparse
import json
import os

import numpy as np

MATCH = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]


def latent(rng, n, phi=0.8):
    f = np.zeros((n, 4))
    f[:, 0] = rng.normal(size=n)
    for t in range(1, 4):
        f[:, t] = phi * f[:, t - 1] + np.sqrt(1 - phi ** 2) * rng.normal(size=n)
    return f


def make_windows(n, anomaly, rng, modes, eps, lam_lo, lam_hi):
    X = np.zeros((n, 4, 4))
    mode = rng.integers(0, modes, n)
    strength = np.zeros(n)
    cause = np.full(n, -1, np.int64)
    for m in range(modes):
        idx = np.flatnonzero(mode == m)
        k = len(idx)
        if k == 0:
            continue
        (a1, b1), (a2, b2) = MATCH[m]
        f1, f2 = latent(rng, k), latent(rng, k)
        X[idx, a1], X[idx, b1] = f1, f1
        X[idx, a2], X[idx, b2] = f2, f2
        if anomaly:
            lam = rng.uniform(lam_lo, lam_hi, k)
            g = latent(rng, k)
            first = rng.integers(0, 2, k) == 0                      # 끊을 쌍: 첫째/둘째
            fsel = np.where(first[:, None], f1, f2)
            tgt = np.where(first, np.where(rng.integers(0, 2, k) == 0, a1, b1),
                           np.where(rng.integers(0, 2, k) == 0, a2, b2))   # 쌍 안에서 바꿀 센서
            X[idx, tgt] = np.sqrt(1 - lam ** 2)[:, None] * fsel + lam[:, None] * g
            strength[idx] = lam / eps
            cause[idx] = tgt                                         # 쌍의 두 센서는 대칭이라 원인 센서는 식별되지 않는다
    X += eps * rng.normal(size=X.shape)
    X /= np.sqrt(1 + eps ** 2)                                       # 센서별 분산을 약 1 로
    return X.astype(np.float32), mode, strength.astype(np.float32), cause


def make_split(n, rng, modes, eps, lam_lo, lam_hi):
    h = n // 2
    Xn, mn, _, _ = make_windows(h, False, rng, modes, eps, lam_lo, lam_hi)
    Xa, ma, st, ca = make_windows(n - h, True, rng, modes, eps, lam_lo, lam_hi)
    X = np.concatenate([Xn, Xa])
    y = np.r_[np.zeros(h), np.ones(n - h)].astype(np.int64)
    atype = np.r_[np.full(h, -1), np.zeros(n - h)].astype(np.int64)
    cause = np.r_[np.full(h, -1), ca].astype(np.int64)
    maha = np.r_[np.zeros(h), st].astype(np.float32)
    mode = np.r_[mn, ma].astype(np.int64)
    o = rng.permutation(n)
    return dict(X=X[o], y=y[o], cause=cause[o], atype=atype[o], maha=maha[o], mode=mode[o])


def oracle_score(X, modes):
    e = []
    for m in range(modes):
        (a1, b1), (a2, b2) = MATCH[m]
        e.append(((X[:, a1] - X[:, b1]) ** 2).sum(1) + ((X[:, a2] - X[:, b2]) ** 2).sum(1))
    return np.min(np.stack(e), axis=0)


def main():
    from sklearn.metrics import roc_auc_score
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset_mode3")
    ap.add_argument("--modes", type=int, choices=[1, 3], default=3)
    ap.add_argument("--n-train", type=int, default=40000)
    ap.add_argument("--n-val", type=int, default=10000)
    ap.add_argument("--n-test", type=int, default=20000)
    ap.add_argument("--eps", type=float, default=0.3, help="쌍 안의 센서 잡음 크기")
    ap.add_argument("--lam-lo", type=float, default=0.6, help="관계를 끊는 정도 하한 (0~1)")
    ap.add_argument("--lam-hi", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    sizes = dict(train=args.n_train, val=args.n_val, test=args.n_test)
    data = {s: make_split(n, rng, args.modes, args.eps, args.lam_lo, args.lam_hi) for s, n in sizes.items()}
    for s, d in data.items():
        np.savez_compressed(os.path.join(args.out, f"dataset_{s}.npz"), **d)
        print(f"[{s}] {len(d['y']):,} 윈도우, 이상 비율 {d['y'].mean():.2f}, 센서별 표준편차 {d['X'].std(axis=(0, 2)).round(3)}")

    tr, te = data["train"], data["test"]
    y = te["y"]
    plain = tr["y"] == 0
    Xp = tr["X"][plain].reshape(plain.sum(), 16).astype(np.float64)
    mu, C = Xp.mean(0), np.cov(Xp.T)
    Ci = np.linalg.inv(C + 1e-3 * np.trace(C) / 16 * np.eye(16))
    d = te["X"].reshape(len(y), 16).astype(np.float64) - mu
    maha = np.einsum("ni,ij,nj->n", d, Ci, d)
    base = dict(
        oracle=float(roc_auc_score(y, oracle_score(te["X"].astype(np.float64), args.modes))),
        maha=float(roc_auc_score(y, maha)),
        var_sum=float(roc_auc_score(y, (te["X"].astype(np.float64) ** 2).sum(axis=(1, 2)))),
    )
    print(f"\n[기준선, Test AUC] oracle(모드를 아는 검출기) {base['oracle']:.3f} | 마할라노비스 {base['maha']:.3f} | 센서별 제곱합 {base['var_sum']:.3f}")
    print("  oracle 이 높고(해가 존재) 센서별 제곱합이 0.5 근처여야 설계대로다.")
    print("  마할라노비스가 높으면 전역 2차 형태로도 풀리는 데이터라서 파트너 선택이 꼭 필요하진 않다는 뜻이다.")
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), baselines=base), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()