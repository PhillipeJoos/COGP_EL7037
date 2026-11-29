# Instala PyTorch con CUDA en el .venv (si falta) y corre el diagnostico de la CNN-5 en KTH.
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs_cola | Out-Null
Start-Transcript -Path ("logs_cola\cola_cnn_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmm")) -Append
Add-Type -Namespace Cola3 -Name Energia -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Cola3.Energia]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null
$py = ".\.venv\Scripts\python.exe"

& $py -c "import torch" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "==== Instalando PyTorch con CUDA 12.8 (~2.5-3 GB)" -ForegroundColor Cyan
    & $py -m pip install torch --index-url https://download.pytorch.org/whl/cu128 2>&1 | Tee-Object -Variable salida | Select-Object -Last 3
}
& $py -c "import torch; ok=torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA:', ok, '|', torch.cuda.get_device_name(0) if ok else 'sin GPU'); raise SystemExit(0 if ok else 3)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "==== torch no ve la GPU: no corro el diagnostico (en CPU tardaria horas)." -ForegroundColor Red
} else {
    Write-Host "==== Prueba rapida (5 epocas)" -ForegroundColor Cyan
    & $py scripts/cnn_kth_diag.py --epochs 5 --seeds 1 --splits 2 --seeds-split 1
    if ($LASTEXITCODE -eq 0) {
        Write-Host ("==== [{0}] Diagnostico completo (60 entrenamientos)" -f (Get-Date -Format "dd HH:mm")) -ForegroundColor Cyan
        & $py scripts/cnn_kth_diag.py
    }
}
Write-Host ("==== [{0}] COLA CNN TERMINADA" -f (Get-Date -Format "dd HH:mm")) -ForegroundColor Green
[Cola3.Energia]::SetThreadExecutionState([uint32]"0x80000000") | Out-Null
Stop-Transcript
