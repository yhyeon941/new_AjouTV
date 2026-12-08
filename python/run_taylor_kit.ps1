# Taylor Attention 골든 모델 키트 생성 (python 폴더에서)
#   powershell -ExecutionPolicy Bypass -File .\run_taylor_kit.ps1
# 필요한 파일: taylor_golden.py, export_taylor_weights.py, exp_q88.py, exp_cause.py, exp_arch_compare.py, exp_head.py, make_dataset_corr.py
# q88_cache 에 이전 실험의 학습 모델이 있으면 재학습하지 않는다 (없으면 약 10분 학습).
# 로그는 logs\ 에 저장.

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null

function Step($tag, $script, $arguments) {
    $log = "logs\$tag.log"
    Write-Host ""
    Write-Host "=== [$tag] start $(Get-Date -Format 'HH:mm:ss') ==="
    "python $script $($arguments -join ' ')" | Out-File -FilePath $log -Encoding utf8
    & python $script @arguments 2>&1 | ForEach-Object {
        $line = "$_"
        Write-Host $line
        $line | Out-File -FilePath $log -Append -Encoding utf8
    }
    Write-Host "=== [$tag] end $(Get-Date -Format 'HH:mm:ss') ==="
}

# X. 자체 점검 (float 대수, 정수 vs float, .mem 왕복)
Step "X_selftest" "taylor_golden.py" @("--selftest")
# Y. 최종 가중치 선택 (Val 기준) -> final_taylor\model_taylor_fp32.npz
Step "Y_export" "export_taylor_weights.py" @("--data", "dataset_t", "--out", "final_taylor")
# Z. 키트 생성 + FP32 와 정수 모델 비교 (t_hard Test)
Step "Z_kit_t" "taylor_golden.py" @("--weights", "final_taylor\model_taylor_fp32.npz", "--data", "dataset_t_hard", "--out", "kit_taylor", "--eval-n", "20000")
# AA. 같은 가중치를 corr Test 로 평가 (키트는 만들지 않음) + 반올림 방식 비교
Step "AA_eval_corr" "taylor_golden.py" @("--weights", "final_taylor\model_taylor_fp32.npz", "--data", "dataset_corr", "--no-kit", "--eval-n", "20000")
Step "AB_eval_trunc" "taylor_golden.py" @("--weights", "final_taylor\model_taylor_fp32.npz", "--data", "dataset_t_hard", "--no-kit", "--eval-n", "20000", "--rounding", "trunc")

Write-Host ""
Write-Host "done. send logs\X..AB logs, and the kit_taylor folder is the RTL test kit"