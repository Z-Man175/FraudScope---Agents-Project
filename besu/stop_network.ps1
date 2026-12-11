# Stop the native Besu QBFT network started by besu/start_network.ps1.
#
#   powershell -ExecutionPolicy Bypass -File besu/stop_network.ps1                    # all nodes
#   powershell -ExecutionPolicy Bypass -File besu/stop_network.ps1 -Node validator3   # one node
#   ... -Reset   also deletes chain data (keeps keys and genesis), for a fresh chain on next start
param(
    [string]$Node = "",
    [switch]$Reset
)
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Net = Join-Path $Here "network"
$pidFile = Join-Path $Net "pids.json"
$pids = @{}
if (Test-Path $pidFile) {
    (Get-Content $pidFile -Raw | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $pids[$_.Name] = [int]$_.Value }
}
foreach ($name in @($pids.Keys)) {
    if ($Node -ne "" -and $name -ne $Node) { continue }
    $id = $pids[$name]
    if (Get-Process -Id $id -ErrorAction SilentlyContinue) {
        & taskkill.exe /PID $id /T /F | Out-Null   # besu.bat -> java child: kill the tree
        Write-Host "stopped $name (pid $id)"
    } else {
        Write-Host "$name was not running"
    }
    $pids.Remove($name)
}
if ($pids.Count -gt 0) { $pids | ConvertTo-Json | Set-Content $pidFile -Encoding utf8 }
elseif (Test-Path $pidFile) { Remove-Item $pidFile }

if ($Reset) {
    $cfg = Get-Content (Join-Path $Net "nodes.json") -Raw | ConvertFrom-Json
    foreach ($n in $cfg.nodes) {
        if ($Node -ne "" -and $n.name -ne $Node) { continue }
        if (Test-Path $n.data) { Remove-Item -Recurse -Force $n.data; New-Item -ItemType Directory $n.data | Out-Null }
    }
    $dep = Join-Path $Here "..\contracts\deployments\besu.json"
    if ($Node -eq "" -and (Test-Path $dep)) { Remove-Item $dep }
    Write-Host "chain data reset"
}
