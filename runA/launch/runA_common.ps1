# Shared helpers for the Run A PowerShell scripts. Dot-source it:  . "$PSScriptRoot\runA_common.ps1"
# Rules from docs/documentation.md §5.5: run as script files (powershell -NoProfile -ExecutionPolicy Bypass -File X.ps1);
# remote bash commands go in PS single-quoted strings, bash single quotes written as '', no double quotes inside;
# grep patterns without spaces; pkill patterns with the bracket trick; REST via Invoke-RestMethod (runpodctl is not on
# PATH under -NoProfile). The API key is read from config.toml and NEVER printed or written to a file.
$ErrorActionPreference = "Continue"
$Base = "C:\Users\chase\valence-runpod"
$Repo = Join-Path $Base "hidden-valence-ablation"
$RunA = Join-Path $Repo "runA"
$SshKey = "C:\Users\chase\.ssh\runpod_ed25519"
$PodFile = Join-Path $RunA "launch\runA_pod.json"          # id, ip, port, dc, volume id (no secrets)
$SshOpts = @("-i", $SshKey, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL", "-o", "LogLevel=ERROR",
             "-o", "ConnectTimeout=25", "-o", "ServerAliveInterval=30")

function Get-RunpodKey {
  $line = Get-Content "$env:USERPROFILE\.runpod\config.toml" -ErrorAction Stop | Select-String "apikey" | Select-Object -First 1
  if (-not $line) { throw "no apikey in config.toml" }
  return ($line.Line -split "'")[1]
}

function Invoke-Rp([string]$Method, [string]$Path, $Body = $null) {
  $h = @{ Authorization = "Bearer $(Get-RunpodKey)" }
  $uri = "https://rest.runpod.io/v1/$Path"
  if ($Body -ne $null) {
    return Invoke-RestMethod -Uri $uri -Headers $h -Method $Method -ContentType "application/json" -Body ($Body | ConvertTo-Json -Depth 8 -Compress)
  }
  return Invoke-RestMethod -Uri $uri -Headers $h -Method $Method
}

function Read-PodInfo {
  if (-not (Test-Path $PodFile)) { throw "no $PodFile; run create_pod_runA.ps1 first" }
  return Get-Content $PodFile -Raw | ConvertFrom-Json
}

function Save-PodInfo($info) {
  $info | ConvertTo-Json -Depth 5 | Set-Content -Path $PodFile -Encoding ascii
}

function Get-PodSsh([string]$PodId) {
  # poll the REST pod record until the public ip and the port mapped to 22 are known
  for ($i = 0; $i -lt 60; $i++) {
    try {
      $p = Invoke-Rp GET "pods/$PodId"
      $port = $null
      if ($p.portMappings) { $port = $p.portMappings.'22' }
      if ($p.publicIp -and $port) { return @{ ip = $p.publicIp; port = [int]$port } }
    } catch { }
    Start-Sleep -Seconds 10
  }
  throw "pod $PodId has no public ssh endpoint after 10 min"
}

function Invoke-PodSsh($info, [string]$Cmd) {
  ssh @SshOpts -p $info.port "root@$($info.ip)" $Cmd 2>&1
}
