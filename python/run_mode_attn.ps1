# 분석 C: 파트너 선택이 필요한 데이터에서 softmax / Taylor(d_k=4,2,1) / uniform 비교 (python 폴더에서)
#   powershell -ExecutionPolicy Bypass -File .\run_mode_attn.ps1
# 필요한 파일: make_dataset_mode.py, exp_arch_compare.py(수정판), exp_head.py, make_dataset_corr.py, make_dataset.py
# 예상 소요: 구조 7개 x 시작값 5회 x 2 데이터셋. 모델이 작아 CPU 에서 수십 분 안쪽(데이터가 작아서 기존 실험보다 빠를 것).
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

$only = "softmax,sm_dk2,centered_gate,cg_dk2,cg_dk1,uniform,raw_square"

# AC1. 데이터 생성 (모드 3개 섞음 = 파트너 선택 필요, 모드 1개 = 대조군)
Step "AC1_make_mode3" "make_dataset_mode.py" @("--modes", "3", "--out", "dataset_mode3")
Step "AC2_make_mode1" "make_dataset_mode.py" @("--modes", "1", "--out", "dataset_mode1")
# AC3. 파트너 선택이 필요한 경우
Step "AC3_arch_mode3" "exp_arch_compare.py" @("--data", "dataset_mode3", "--out", "arch_out_mode3", "--only", $only, "--seeds", "5")
# AC4. 대조군: 고정된 관계 (선택 불필요)
Step "AC4_arch_mode1" "exp_arch_compare.py" @("--data", "dataset_mode1", "--out", "arch_out_mode1", "--only", $only, "--seeds", "5")

Write-Host ""
Write-Host "done. send logs\AC1..AC4 logs"