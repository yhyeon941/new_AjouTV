#!/usr/bin/env python
"""
학습된 Taylor Attention 모델(exp_q88.py / exp_cause_breakdown.py 가 만든 q88_cache)에서 최종 가중치를 골라 npz 로 저장한다.
exp_q88.py, exp_cause.py, exp_arch_compare.py 와 같은 폴더(python)에 둔다. taylor_golden.py 의 입력을 만든다.

선택 기준은 Val 만 사용: 원인 head 를 함께 학습한 경우 (Val AUC + Val 원인 정확도) / 2, 아니면 Val AUC.  Test 는 보고용으로만 출력한다.
캐시에 없으면 exp_q88 과 같은 설정으로 학습한다 (같은 --data, --cause-weight, --epochs 이면 캐시를 그대로 쓴다).

사용법
  python export_taylor_weights.py --data dataset_t --out final_taylor
  python export_taylor_weights.py --data dataset_corr --out final_taylor_corr
  python export_taylor_weights.py --data dataset_t --out final_taylor_dk4 --only centered_gate     (d_k=4)
  (--only 기본값은 cg_dk2 = d_k 2, centered_gate = d_k 4, --cause-weight 기본값은 0.3, --seeds 기본값은 5)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_arch_compare as ac  # noqa: E402
import exp_cause as ec  # noqa: E402
import exp_q88 as eq  # noqa: E402


def main():
    ap = eq.build_parser()
    ap.set_defaults(only="cg_dk2", out="final_taylor")
    args = ap.parse_args()
    name = args.only.split(",")[0].strip()
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    os.makedirs(args.out, exist_ok=True)
    tr, va, te, bench = eq.load_data(args)
    print(f"구조 {name}  데이터 {args.data}  cause-weight {args.cause_weight}  시작값 {args.seeds}회")
    cands = []
    for s in range(args.seeds):
        model, v_auc, ep, cached = eq.get_model(name, tr, va, args, args.seed + s)
        v_head = ec.head_acc(model, va) if args.cause_weight > 0 else 0.0
        score = 0.5 * (v_auc + v_head) if args.cause_weight > 0 else v_auc
        zt = ac.predict(model.base, te["X"])
        t_auc = ac.metrics(zt, te, bench)["auc"]
        cands.append(dict(seed=args.seed + s, score=score, val_auc=v_auc, val_head=v_head, test_auc=t_auc, model=model))
        print(f"  시작값 {s + 1}/{args.seeds}: Val AUC {v_auc:.3f}  Val 원인 {v_head:.3f}  선택점수 {score:.4f}  (Test AUC {t_auc:.3f}, 보고용)"
              f"{' [캐시]' if cached else ''}", flush=True)
    best = max(cands, key=lambda c: c["score"])
    w = eq.extract(best["model"])
    np.savez(os.path.join(args.out, "model_taylor_fp32.npz"), wq=w["wq"], wk=w["wk"], wv=w["wv"], wfc=w["wfc"], b=w["b"],
             gamma=w["gamma"], u=w["u"], ub=w["ub"], name=name, seed=best["seed"])
    meta = dict(structure=name, data=args.data, seed=best["seed"], cause_weight=args.cause_weight, val_auc=best["val_auc"],
                val_head_acc=best["val_head"], test_auc_report_only=best["test_auc"], gamma=w["gamma"],
                d_k=int(w["wq"].shape[1]), tied=bool(np.array_equal(w["wq"], w["wk"])))
    with open(os.path.join(args.out, "model_taylor_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n선택: 시작값 {best['seed']}  (Val AUC {best['val_auc']:.3f}, Val 원인 {best['val_head']:.3f})")
    print(f"저장: {args.out}/model_taylor_fp32.npz, model_taylor_meta.json")
    print("다음: python taylor_golden.py --weights " + os.path.join(args.out, "model_taylor_fp32.npz") + " --data dataset_t_hard --out kit_taylor --eval-n 20000")


if __name__ == "__main__":
    main()