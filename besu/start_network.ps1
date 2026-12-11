# Start the 4-validator Besu QBFT network natively on localhost (no Docker).
#
#   python besu/setup_network.py                                   # once: keys, genesis, configs
#   powershell -ExecutionPolicy Bypass -File besu/start_network.ps1
#   powershell -ExecutionPolicy Bypass -File besu/start_network.ps1 -Node validator3   # (re)start one node
#
# Needs, unzipped under besu/tools/ (gitignored):
#   besu-24.10.0/                    Besu binary distribution
#   jdk-21*/ or jdk-21*-jre/         portable Eclipse Temurin Java 21 (no installer, no admin)
# RPC: validator1..4 on http://127.0.0.1:8545..8548. P2P: 30303..30306. Logs: besu/network/validatorN/besu.log
param(
    [string]$Node = "",
    [int]$TimeoutSeconds = 180
)
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Net = Join-Path $Here "network"
$Tools = Join-Path $Here "tools"

$nodesFile = Join-Path $Net "nodes.json"
if (-not (Test-Path $nodesFile)) { throw "No $nodesFile. Run: python besu/setup_network.py" }
$cfg = Get-Content $nodesFile -Raw | ConvertFrom-Json

$java = Get-ChildItem $Tools -Directory -Filter "jdk-21*" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -eq $java) { throw "No Java 21 under $Tools (expected a folder named jdk-21*)" }
$besuDir = Get-ChildItem $Tools -Directory -Filter "besu-*" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -eq $besuDir) { throw "No Besu under $Tools (expected a folder named besu-*)" }
$besu = Join-Path $besuDir.FullName "bin\besu.bat"
$env:JAVA_HOME = $java.FullName
$env:PATH = (Join-Path $java.FullName "bin") + ";" + $env:PATH

$pidFile = Join-Path $Net "pids.json"
$pids = @{}
if (Test-Path $pidFile) {
    (Get-Content $pidFile -Raw | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $pids[$_.Name] = [int]$_.Value }
}

function Test-Rpc([int]$Port, [string]$Method) {
    try {
        $body = '{"jsonrpc":"2.0","method":"' + $Method + '","params":[],"id":1}'
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 2
        return $r.result
    } catch { return $null }
}

$targets = $cfg.nodes | Where-Object { $Node -eq "" -or $_.name -eq $Node }
if (-not $targets) { throw "Unknown node '$Node'" }
foreach ($n in $targets) {
    if ($pids.ContainsKey($n.name) -and (Get-Process -Id $pids[$n.name] -ErrorAction SilentlyContinue)) {
        Write-Host "$($n.name) already running (pid $($pids[$n.name]))"; continue
    }
    if ($null -ne (Test-Rpc $n.rpc_port "web3_clientVersion")) {
        throw "Port $($n.rpc_port) is already in use (is a Hardhat node running?). Stop it first."
    }
    $p = Start-Process -FilePath $besu -ArgumentList "--config-file=`"$($n.config)`"" `
        -RedirectStandardOutput $n.log -RedirectStandardError ($n.log + ".err") -WindowStyle Hidden -PassThru
    $pids[$n.name] = $p.Id
    Write-Host "started $($n.name) (pid $($p.Id)) rpc :$($n.rpc_port) p2p :$($n.p2p_port)"
    if ($n.name -eq "validator1" -and $Node -eq "") { Start-Sleep -Seconds 3 }  # let the bootnode come up first
}
$pids | ConvertTo-Json | Set-Content $pidFile -Encoding utf8

# Wait until every node answers and blocks are being produced.
$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
$first = $null
while ((Get-Date) -lt $deadline) {
    $up = @($cfg.nodes | Where-Object { $null -ne (Test-Rpc $_.rpc_port "eth_blockNumber") }).Count
    $bn = Test-Rpc $cfg.nodes[0].rpc_port "eth_blockNumber"
    if ($null -ne $bn) {
        $h = [Convert]::ToInt64($bn, 16)
        if ($null -eq $first) { $first = $h }
        if ($up -eq $cfg.nodes.Count -and $h -ge ($first + 2)) {
            $peers = [Convert]::ToInt64((Test-Rpc $cfg.nodes[0].rpc_port "net_peerCount"), 16)
            Write-Host "QBFT network up: $up/$($cfg.nodes.Count) nodes, block $h, validator1 has $peers peers"
            exit 0
        }
    }
    Start-Sleep -Seconds 2
}
Write-Error "Timed out after $TimeoutSeconds s waiting for blocks. See besu/network/validator*/besu.log"
exit 1
