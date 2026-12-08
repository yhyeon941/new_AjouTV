# 최종 후보 cg_dk2 로 원인 센서 실험 (python 폴더에서)
#   powershell -ExecutionPolicy Bypass -File .\run_cause_dk2.ps1
# 비교 기준으로 centered_gate(풀 크기)를 같이 돌림. 로그는 logs\ 에 저장.

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null

function Step($tag, $arguments) {
    $log = "logs\$tag.log"
    Write-Host ""
    Write-Host "=== [$tag] start $(Get-Date -Format 'HH:mm:ss') ==="
    "python exp_cause.py $($arguments -join ' ')" | Out-File -FilePath $log -Encoding utf8
    & python exp_cause.py @arguments 2>&1 | ForEach-Object {
        $line = "$_"
        Write-Host $line
        $line | Out-File -FilePath $log -Append -Encoding utf8
    }
    Write-Host "=== [$tag] end $(Get-Date -Format 'HH:mm:ss') ==="
}

$only = "centered_gate,cg_dk2"

# O. t_hard: 탐지만 학습 (contrib / loo 확인)
Step "O_dk2_t_w0"    @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "cause_dk2_t_w0", "--only", $only, "--cause-weight", "0")
# P. t_hard: 원인 헤드 함께 학습 (가중치 1 / 0.3 으로 AUC 손실과 원인 정확도 균형 확인)
Step "P_dk2_t_w1"    @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "cause_dk2_t_w1", "--only", $only, "--cause-weight", "1")
Step "Q_dk2_t_w03"   @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "cause_dk2_t_w03", "--only", $only, "--cause-weight", "0.3")
# R. corr: 같은 실험
Step "R_dk2_corr_w1"  @("--data", "dataset_corr", "--out", "cause_dk2_corr_w1", "--only", $only, "--cause-weight", "1")
Step "S_dk2_corr_w03" @("--data", "dataset_corr", "--out", "cause_dk2_corr_w03", "--only", $only, "--cause-weight", "0.3")

Write-Host ""
Write-Host "done. send logs\O..S logs"