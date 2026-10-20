# Verify that no Run A pod is still billing: REST pod list (status per pod) and an ssh probe of the saved pod.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File verify_stopped_runA.ps1
. "$PSScriptRoot\runA_common.ps1"
try {
  $pods = @(Invoke-Rp GET "pods")
  if ($pods.Count -eq 0) { Write-Host "no pods on the account" }
  $pods | ForEach-Object { "{0} {1} desired={2} gpu={3} `${4}/h" -f $_.id, $_.name, $_.desiredStatus, $_.gpuCount, $_.costPerHr }
} catch { Write-Host "pods API: $($_.Exception.Message)" }
try {
  $vols = @(Invoke-Rp GET "networkvolumes")
  $vols | ForEach-Object { "volume {0} {1} {2} GB in {3}" -f $_.id, $_.name, $_.size, $_.dataCenterId }
} catch { Write-Host "volumes API: $($_.Exception.Message)" }
if (Test-Path $PodFile) {
  $info = Read-PodInfo
  $o = ssh @SshOpts -o ConnectTimeout=10 -p $info.port "root@$($info.ip)" 'echo STILL-UP' 2>&1
  if ($o -match "STILL-UP") { Write-Host "WARNING: $($info.name) still answers ssh" } else { Write-Host "$($info.name): ssh does not answer (stopped)" }
}
