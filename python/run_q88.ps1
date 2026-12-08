# Q8.8 에뮬레이션 + 원인 센서 정확도 분해 (python 폴더에서)
#   powershell -ExecutionPolicy Bypass -File .\run_q88.ps1
# 필요한 파일: exp_q88.py, exp_cause_breakdown.py, exp_cause.py, exp_arch_compare.py, exp_head.py, make_dataset_corr.py
# 예상 소요: 약 20~25분 (모델 학습이 대부분. 학습된 모델은 q88_cache 에 저장돼 뒤 단계에서 재사용)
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

# T. t_hard: Q8.8 에뮬레이션 (A 편차 생존, 비트 폭, gamma 흡수)
Step "T_q88_t"    "exp_q88.py" @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "q88_t")
# U. corr: 같은 실험
Step "U_q88_corr" "exp_q88.py" @("--data", "dataset_corr", "--out", "q88_corr")
# V. 원인 정확도 분해 (캐시된 모델 재사용)
Step "V_break_t"    "exp_cause_breakdown.py" @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "breakdown_t")
Step "W_break_corr" "exp_cause_breakdown.py" @("--data", "dataset_corr", "--out", "breakdown_corr")

Write-Host ""
Write-Host "done. send logs\T..W logs"