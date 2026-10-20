# Create the Run A pod: RTX PRO 6000 Blackwell Server Edition, secure cloud, 200 GB container disk (HF cache),
# a 10 GB NETWORK VOLUME mounted at /workspace (code, results, logs, archives survive a stop or a lost PC link),
# ssh on 22/tcp. The data center is chosen where the GPU is in stock; an existing volume named $VolumeName is reused
# when its data center has stock (so the main run finds the smoke results already on the volume).
# Usage:  powershell -NoProfile -ExecutionPolicy Bypass -File create_pod_runA.ps1 [-Name runA-smoke] [-DryRun]
# The API key is read from config.toml and never printed; the REST response (which echoes env) is not printed either.
param([string]$Name = "runA-smoke", [string]$VolumeName = "runA-results", [int]$VolumeGb = 10,
      [string[]]$DataCenters = @(), [string[]]$ExcludeDataCenters = @(), [switch]$DryRun)
. "$PSScriptRoot\runA_common.ps1"
$Gpu = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
$Image = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
$key = Get-RunpodKey

# ---- data centers with stock (runpodctl gpu list carries per-DC availability); fallback: -DataCenters ----
$ranked = @()
try {
  $env:RUNPOD_API_KEY = $key
  $raw = & (Join-Path $Base "runpodctl.exe") gpu list --include-unavailable 2>$null
  Remove-Item Env:\RUNPOD_API_KEY -ErrorAction SilentlyContinue
  $gl = $raw | Out-String | ConvertFrom-Json
  # exact gpuId match: runpodctl 3.x rows carry gpuId/displayName (no 'id'), and the MIG slices
  # ("... Server Edition MIG 1g.24gb") would also match a wildcard (review 2026-10-21)
  $g = @($gl | Where-Object { ($_.gpuId -eq $Gpu) -or ($_.id -eq $Gpu) })[0]
  if ($g) {
    $order = @{ "High" = 0; "Medium" = 1; "Low" = 2 }
    $ranked = @($g.dataCenterAvailability | Where-Object { $order.ContainsKey([string]$_.stockStatus) } |
                Sort-Object { $order[[string]$_.stockStatus] } | ForEach-Object { $_.dataCenterId })
    Write-Host ("GPU {0}: stock in {1}" -f $Gpu, ($ranked -join ", "))
  }
} catch { Remove-Item Env:\RUNPOD_API_KEY -ErrorAction SilentlyContinue; Write-Host "gpu list unavailable: $($_.Exception.Message)" }
if ($DataCenters.Count -gt 0) { $ranked = @($DataCenters + $ranked | Select-Object -Unique) }
if ($ExcludeDataCenters.Count -gt 0) { $ranked = @($ranked | Where-Object { $ExcludeDataCenters -notcontains $_ }) }
if ($ranked.Count -eq 0) { Write-Host "no data center with RTX PRO 6000 stock found; pass -DataCenters to try specific ones"; exit 1 }

# ---- prefer the data center of an existing results volume ----
$vols = @()
try { $vols = @(Invoke-Rp GET "networkvolumes") } catch { Write-Host "networkvolumes list failed: $($_.Exception.Message)" }
$existing = @($vols | Where-Object { $_.name -eq $VolumeName })
foreach ($v in $existing) {
  if ($ranked -contains $v.dataCenterId) { $ranked = @($v.dataCenterId) + @($ranked | Where-Object { $_ -ne $v.dataCenterId }) }
  else { Write-Host "existing volume $($v.id) in $($v.dataCenterId) has no GPU stock now; a new volume will be needed (push with -WithResults)" }
}

$podEnv = @{ RUNPOD_API_KEY = $key; HF_HOME = "/root/hf"; HF_HUB_ENABLE_HF_TRANSFER = "1" }
foreach ($dc in $ranked) {
  $vol = @($existing | Where-Object { $_.dataCenterId -eq $dc })[0]
  $created = $false
  if (-not $vol) {
    Write-Host "creating network volume $VolumeName ($VolumeGb GB) in $dc"
    if ($DryRun) { $vol = @{ id = "DRYRUN"; dataCenterId = $dc } }
    else {
      try { $vol = Invoke-Rp POST "networkvolumes" @{ name = $VolumeName; size = $VolumeGb; dataCenterId = $dc }; $created = $true }
      catch { Write-Host "  volume create failed in ${dc}: $($_.Exception.Message)"; continue }
    }
  }
  $body = @{ name = $Name; imageName = $Image; gpuTypeIds = @($Gpu); gpuCount = 1; cloudType = "SECURE";
             containerDiskInGb = 200; networkVolumeId = $vol.id; volumeMountPath = "/workspace"; ports = @("22/tcp");
             dataCenterIds = @($dc); env = $podEnv }
  Write-Host "creating pod $Name on $Gpu in $dc with volume $($vol.id)"
  if ($DryRun) { $redacted = $body.Clone(); $redacted.env = @{ RUNPOD_API_KEY = "<redacted>"; HF_HOME = "/root/hf" }; $redacted | ConvertTo-Json -Depth 5; exit 0 }
  try {
    $pod = Invoke-Rp POST "pods" $body
  } catch {
    Write-Host "  pod create failed in ${dc}: $($_.Exception.Message)"
    if ($created) { try { Invoke-Rp DELETE "networkvolumes/$($vol.id)" | Out-Null; Write-Host "  removed the new volume $($vol.id)" } catch { } }
    continue
  }
  Write-Host ("pod {0} created: {1}, `${2}/h" -f $pod.id, $pod.desiredStatus, $pod.costPerHr)
  $ssh = Get-PodSsh $pod.id
  Save-PodInfo ([ordered]@{ id = $pod.id; name = $Name; dc = $dc; volumeId = $vol.id; ip = $ssh.ip; port = $ssh.port;
                            costPerHr = $pod.costPerHr; created = (Get-Date).ToString("s") })
  Write-Host "ssh: root@$($ssh.ip) -p $($ssh.port)  (saved to $PodFile)"
  for ($i = 0; $i -lt 30; $i++) {
    $o = ssh @SshOpts -p $ssh.port "root@$($ssh.ip)" 'echo SSH-OK; nvidia-smi -L; df -h / /workspace | tail -2' 2>&1
    if ($o -match "SSH-OK") { $o; exit 0 }
    Start-Sleep -Seconds 10
  }
  Write-Host "pod created but ssh not answering yet; retry status_runA.ps1 in a minute"
  exit 0
}
Write-Host "no data center accepted the pod"
exit 1
