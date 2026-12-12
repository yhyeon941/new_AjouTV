# Taylor Attention d_k=4 골든 모델 키트 생성 (python 폴더에서)
#   powershell -ExecutionPolicy Bypass -File .\run_taylor_kit_dk4.ps1
# d_k=2 용 run_taylor_kit.ps1 은 그대로 둔다 (final_taylor, kit_taylor 는 건드리지 않음).
# 이 스크립트가 만드는 것: final_taylor_dk4\model_taylor_fp32.npz,  kit_taylor_dk4\ (RTL 비트 비교용 .mem 전부)
# q88_cache 에 같은 설정(--data dataset_t, --cause-weight 0.3) 의 centered_gate 학습 모델이 있으면 재학습하지 않는다.
# 없으면 시작값 5회 학습 (cg_dk2 때처럼 약 10분 정도 예상, 직접 재 본 값은 아님).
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

# D1. 자체 점검 (d_k=2, 4 둘 다: 흡수 대수, 정수 vs float, .mem 왕복)
Step "D1_selftest" "taylor_golden.py" @("--selftest")
# D2. 최종 가중치 선택 (Val 기준, 구조 centered_gate = d_k 4) -> final_taylor_dk4\model_taylor_fp32.npz
Step "D2_export" "export_taylor_weights.py" @("--data", "dataset_t", "--out", "final_taylor_dk4", "--only", "centered_gate")
# D3. 키트 생성 + FP32 와 정수 모델 비교 (t_hard Test)
Step "D3_kit_t" "taylor_golden.py" @("--weights", "final_taylor_dk4\model_taylor_fp32.npz", "--data", "dataset_t_hard", "--out", "kit_taylor_dk4", "--eval-n", "20000")
# D4. 같은 가중치를 corr Test 로 평가 (키트는 만들지 않음) + 반올림 방식 비교
Step "D4_eval_corr" "taylor_golden.py" @("--weights", "final_taylor_dk4\model_taylor_fp32.npz", "--data", "dataset_corr", "--no-kit", "--eval-n", "20000")
Step "D5_eval_trunc" "taylor_golden.py" @("--weights", "final_taylor_dk4\model_taylor_fp32.npz", "--data", "dataset_t_hard", "--no-kit", "--eval-n", "20000", "--rounding", "trunc")

Write-Host ""
Write-Host "done. send logs\D1..D5 logs. kit_taylor_dk4 folder is the RTL test kit for DK=4."