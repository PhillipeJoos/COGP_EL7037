# Cola 2 (en paralelo con cola_bruhn.ps1): JAFFE_SI con 8 workers.
# Usa skip_cola2.txt; la cola 1 tiene estas combinaciones en skip_local.txt.
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs_cola | Out-Null
Start-Transcript -Path ("logs_cola\cola_jaffe_si_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmm")) -Append
Add-Type -Namespace Cola2 -Name Energia -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Cola2.Energia]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
$env:OMP_NUM_THREADS = 1; $env:MKL_NUM_THREADS = 1; $env:OPENBLAS_NUM_THREADS = 1
$env:COGP_SKIP_FILE = "skip_cola2.txt"
$py = ".\.venv\Scripts\python.exe"
$W = 8
function Paso($titulo, [string[]]$argumentos) {
    Write-Host ""
    Write-Host ("==== [{0}] {1}" -f (Get-Date -Format "dd HH:mm"), $titulo) -ForegroundColor Cyan
    & $py @argumentos
}
Paso "A_nsga en JAFFE_SI, semillas 1-5" @("run.py", "-s", "A_nsga", "-d", "JAFFE_SI", "--seeds", "1-5", "--workers", "$W")
Paso "A B C D en JAFFE_SI, semillas 4-5" @("run.py", "-s", "A", "B", "C", "D", "-d", "JAFFE_SI", "--seeds", "4-5", "--workers", "$W")
Write-Host ("==== [{0}] COLA 2 TERMINADA" -f (Get-Date -Format "dd HH:mm")) -ForegroundColor Green
[Cola2.Energia]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
Stop-Transcript
