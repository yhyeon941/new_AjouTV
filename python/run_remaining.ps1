# 남은 실험 전부 한 번에 (python 폴더에서). 예상 소요 약 1.5~2시간. 로그는 logs\ 에 저장.
#   powershell -ExecutionPolicy Bypass -File .\run_remaining.ps1
# 중요한 순서: J,K(배포 검증) -> F~I(원인 센서) -> L(uniform 분해). 중간에 멈춰도 끝난 단계는 쓸 수 있다.
# 실행 중 PC 가 절전으로 들어가지 않게 할 것.

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null

function Step($script, $tag, $arguments) {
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

foreach ($d in @("dataset_t", "dataset_t_hard", "dataset_corr")) {
    if (-not (Test-Path $d)) { Write-Host "no data folder: $d"; exit 1 }
}

# J, K: centered_gate 로 학습 -> uniform 으로 변환 -> 미세조정 (배포 검증)
Step "exp_deploy.py" "J_deploy_t" @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "deploy_t", "--mode", "deploy", "--seeds", "5")
Step "exp_deploy.py" "K_deploy_corr" @("--data", "dataset_corr", "--out", "deploy_corr", "--mode", "deploy", "--seeds", "5")

# F~I: 원인 센서 (탐지만 학습 w0 / 원인 라벨도 함께 학습 w1)
Step "exp_cause.py" "F_cause_t_w0" @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "cause_t_w0", "--cause-weight", "0")
Step "exp_cause.py" "G_cause_t_w1" @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "cause_t_w1", "--cause-weight", "1")
Step "exp_cause.py" "H_cause_corr_w0" @("--data", "dataset_corr", "--out", "cause_corr_w0", "--cause-weight", "0")
Step "exp_cause.py" "I_cause_corr_w1" @("--data", "dataset_corr", "--out", "cause_corr_w1", "--cause-weight", "1")

# L: 직접 학습한 uniform 이 낮은 이유 분해 (Wv 초기 크기 x 학습률)
Step "exp_deploy.py" "L_sweep_t" @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "sweep_t", "--mode", "sweep", "--seeds", "5", "--epochs", "150", "--patience", "30")

Write-Host ""
Write-Host "done. send logs\J_, K_, F_, G_, H_, I_, L_ logs"