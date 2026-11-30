<#
.SYNOPSIS
    One-click starter for SkyCast ML (Backend + Frontend + Cloudflare Tunnel + Vercel auto-sync).
#>

$ErrorActionPreference = "SilentlyContinue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "`n[1/4] Cleaning up old processes on ports 8000 & 5173..." -ForegroundColor Cyan
Stop-Process -Name cloudflared, uvicorn -Force -ErrorAction SilentlyContinue
Get-NetTCPConnection -LocalPort 8000, 5173 -ErrorAction SilentlyContinue | ForEach-Object {
    Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 1

Write-Host "[2/4] Starting FastAPI Backend (port 8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; uvicorn api:app --host 0.0.0.0 --port 8000" -WindowStyle Minimized

Write-Host "[3/4] Starting React Vite Frontend (port 5173)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root\frontend'; npm run dev -- --host --port 5173" -WindowStyle Minimized

Write-Host "[4/4] Starting Cloudflare Tunnel & syncing frontend/vercel.json..." -ForegroundColor Cyan
$CfExe = "C:\Program Files (x86)\cloudflared\cloudflared.exe"
if (-not (Test-Path $CfExe)) { $CfExe = "cloudflared" }
$LogFile = Join-Path $env:TEMP "skycast_cloudflared.log"
Remove-Item $LogFile -Force -ErrorAction SilentlyContinue

Start-Process $CfExe -ArgumentList "tunnel --url http://localhost:8000 --logfile `"$LogFile`"" -WindowStyle Minimized

$TunnelUrl = $null
for ($i = 0; $i -lt 25; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path $LogFile) {
        $Match = Select-String -Path $LogFile -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" | Select-Object -First 1
        if ($Match) {
            $TunnelUrl = $Match.Matches[0].Value
            break
        }
    }
}

if ($TunnelUrl) {
    $VercelJson = @"
{
  "rewrites": [
    {
      "source": "/api/(.*)",
      "destination": "$TunnelUrl/api/`$1"
    },
    {
      "source": "/figures/(.*)",
      "destination": "$TunnelUrl/figures/`$1"
    },
    {
      "source": "/predict(.*)",
      "destination": "$TunnelUrl/predict`$1"
    }
  ]
}
"@
    $Utf8NoBom = New-Object System.Text.UTF8Encoding $False
    [System.IO.File]::WriteAllText((Join-Path $Root "frontend\vercel.json"), $VercelJson, $Utf8NoBom)
    git add frontend/vercel.json | Out-Null
    git commit -m "chore: auto-update vercel.json tunnel URL" | Out-Null
    git push origin main | Out-Null

    Write-Host "`n==========================================" -ForegroundColor Green
    Write-Host " SkyCast ML Started Successfully!" -ForegroundColor Green
    Write-Host " Local Frontend : http://localhost:5173"
    Write-Host " Local Backend  : http://localhost:8000/health"
    Write-Host " Public Tunnel  : $TunnelUrl"
    Write-Host " Vercel Config  : Updated & pushed to GitHub"
    Write-Host "==========================================`n" -ForegroundColor Green
} else {
    Write-Host "`n[WARN] Tunnel URL not detected within 25s. Check $LogFile" -ForegroundColor Yellow
}
