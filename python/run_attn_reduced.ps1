# attention 구조(QK, score, 정규화, AV)를 유지하면서 곱셈을 줄인 변형 비교 (python 폴더에서)
#   powershell -ExecutionPolicy Bypass -File .\run_attn_reduced.ps1
# 예상 소요: 약 40~50분. 로그는 logs\ 에 저장.
# 비교: softmax(현재 RTL) / centered_gate(QK 4차원) / 키 차원 2, 1 / Wq=Wk 공유

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null

function Step($tag, $arguments) {
    $log = "logs\$tag.log"
    Write-Host ""
    Write-Host "=== [$tag] start $(Get-Date -Format 'HH:mm:ss') ==="
    "python exp_arch_compare.py $($arguments -join ' ')" | Out-File -FilePath $log -Encoding utf8
    & python exp_arch_compare.py @arguments 2>&1 | ForEach-Object {
        $line = "$_"
        Write-Host $line
        $line | Out-File -FilePath $log -Append -Encoding utf8
    }
    Write-Host "=== [$tag] end $(Get-Date -Format 'HH:mm:ss') ==="
}

$only = "softmax,centered_gate,cg_dk2,cg_dk1,cg_dk2_tied,cg_dk1_tied"

Step "M_reduced_t" @("--data", "dataset_t", "--eval-data", "dataset_t_hard", "--out", "arch_out_M_t", "--only", $only, "--seeds", "10")
Step "N_reduced_corr" @("--data", "dataset_corr", "--out", "arch_out_N_corr", "--only", $only, "--seeds", "5")

Write-Host ""
Write-Host "done. send logs\M_ and N_ logs"