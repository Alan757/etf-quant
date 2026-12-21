# Register a local Windows Task Scheduler job to run every weekday at 14:45 BJT (zero delay).
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = (Get-Command python).Source
$ScriptPath = Join-Path $ProjectRoot "scripts\run_daily_paper.py"
$TaskName = "ETF_Quant_Daily_1445"

$Action = New-ScheduledTaskAction `
    -Execute $PythonExe `
    -Argument "`"$ScriptPath`"" `
    -WorkingDirectory $ProjectRoot

$Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At "14:45"
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Run 4-strategy (3x100k ETF + AH monthly) quant paper trading every trading day at 14:45 BJT" `
    -Force

Write-Host "Registered Windows Scheduled Task '$TaskName' at 14:45 Mon-Fri."
Write-Host "Python: $PythonExe"
Write-Host "Script: $ScriptPath"
