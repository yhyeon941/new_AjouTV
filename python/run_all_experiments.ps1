# 남은 실험 일괄 실행 (python 폴더에서 실행)
#   powershell -ExecutionPolicy Bypass -File .\run_all_experiments.ps1
# 앞에서부터 중요한 순서이므로 중간에 멈춰도 끝난 결과는 쓸 수 있다. 각 단계의 출력은 logs\ 에 저장된다.
# 실행 중 PC 가 절전으로 들어가지 않게 할 것 (설정 > 전원 > 절전 안 함). 예상 소요: 약 1~1.5시간.

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null

foreach ($d in @("dataset_t", "dataset_t_hard", "dataset_corr")) {
    if (-not (Test-Path $d)) { Write-Host "데이터 폴더 없음: $d (이 스크립트와 같은 폴더에 있어야 함)"; exit 1 }
}

function Step($tag, $arguments) {
    $log = "logs\$tag.log"
    Write-Host ""
    Write-Host "=== [$tag] 시작 $(Get-Date -Format 'HH:mm:ss') ==="
    "python exp_arch_compare.py $($arguments -join ' ')" | Out-File -FilePath $log -Encoding utf8
    & python exp_arch_compare.py @arguments 2>&1 | ForEach-Object {
        $line = "$_"
        Write-Host $line
        $line | Out-File -FilePath $log -Append -Encoding utf8
    }
    Write-Host "=== [$tag] 끝 $(Get-Date -Format 'HH:mm:ss') ==="
}

# A. 핵심: t_hard 에서 softmax / uniform / 입력 의존 편차 구조들 (10회). 약 15~20분
Step "A_t_hard_core" @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "arch_out_A_t_core",
    "--only", "softmax,uniform,uniform_gate,centered,centered_gate", "--seeds", "10")

# B. 같은 구성을 corr 에서 (5회). 약 8~10분
Step "B_corr_core" @("--data", "dataset_corr", "--out", "arch_out_B_corr_core",
    "--only", "softmax,uniform,uniform_gate,centered,centered_gate", "--seeds", "5")

# C. 2층 softmax (t_hard): 단일층이라서 QK 가 안 쓰이는지. 약 8분
Step "C_t_hard_2layer" @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "arch_out_C_t_L2",
    "--only", "softmax,softmax_L2", "--seeds", "5")

# D. 학습을 더 길게 (epochs 200, patience 30): uniform 과 softmax 차이가 학습 부족 때문인지. 약 20~30분
Step "D_t_hard_long" @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "arch_out_D_t_long",
    "--only", "softmax,uniform,centered", "--seeds", "5", "--epochs", "200", "--patience", "30")

# E. 2층 softmax (corr). 약 8분
Step "E_corr_2layer" @("--data", "dataset_corr", "--out", "arch_out_E_corr_L2",
    "--only", "softmax,softmax_L2", "--seeds", "5")

Write-Host ""
Write-Host "전부 끝. logs\ 폴더의 A~E 로그 5개를 보내주세요."