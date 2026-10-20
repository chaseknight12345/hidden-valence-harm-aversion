# Recover Run A results from the network volume after the GPU pod has stopped (e.g. the PC link was down during the
# PULLED window): create a cheap CPU pod in the volume's data center with the volume at /workspace, scp the archive
# (or a fresh tar of results/ and logs/), then DELETE the CPU pod. The GPU pod is not touched.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File pull_from_volume_runA.ps1 -Tag main [-DryRun]
# NOTE: the CPU-pod REST fields (computeType / cpuFlavorIds / vcpuCount) follow the RunPod REST v1 schema as
# documented; run once with -DryRun and check the body against `runpodctl pod create --help` if the call is refused.
param([ValidateSet("smoke", "main")][string]$Tag = "main", [string]$CpuFlavor = "cpu3c", [int]$Vcpu = 2, [switch]$DryRun)
. "$PSScriptRoot\runA_common.ps1"
$info = Read-PodInfo
if (-not $info.volumeId) { Write-Host "no volume id in $PodFile"; exit 1 }
$body = @{ name = "runA-pull"; computeType = "CPU"; cpuFlavorIds = @($CpuFlavor); vcpuCount = $Vcpu;
           imageName = "runpod/base:0.6.2-cpu"; networkVolumeId = $info.volumeId; volumeMountPath = "/workspace";
           dataCenterIds = @($info.dc); ports = @("22/tcp"); containerDiskInGb = 10 }
if ($DryRun) { $body | ConvertTo-Json -Depth 5; exit 0 }
$pod = $null
try {
  $pod = Invoke-Rp POST "pods" $body
  Write-Host "CPU pod $($pod.id) created in $($info.dc) (`$$($pod.costPerHr)/h)"
  $ssh = Get-PodSsh $pod.id
  $p = @{ ip = $ssh.ip; port = $ssh.port }
  for ($i = 0; $i -lt 30; $i++) {
    $o = ssh @SshOpts -p $p.port "root@$($p.ip)" 'echo SSH-OK' 2>&1
    if ($o -match "SSH-OK") { break }
    Start-Sleep -Seconds 10
  }
  $dst = Join-Path $Base "runA_results\$Tag"
  New-Item -ItemType Directory -Force -Path $dst | Out-Null
  $remote = "/workspace/runA_${Tag}_results.tgz"
  $chk = ssh @SshOpts -p $p.port "root@$($p.ip)" ('ls ' + $remote + ' 2>/dev/null || (cd /workspace/hva/runA && tar czf ' + $remote + ' results logs && echo made-fresh-archive)') 2>&1
  Write-Host $chk
  scp -q @SshOpts -P $p.port "root@$($p.ip):$remote" (Join-Path $dst "runA_${Tag}_results.tgz") 2>&1
  tar.exe -xzf (Join-Path $dst "runA_${Tag}_results.tgz") -C $dst
  Write-Host "extracted to $dst"
} catch {
  Write-Host "failed: $($_.Exception.Message)"
} finally {
  if ($pod -and $pod.id) {
    try { Invoke-Rp DELETE "pods/$($pod.id)" | Out-Null; Write-Host "CPU pod $($pod.id) deleted" }
    catch { Write-Host "WARNING: could not delete CPU pod $($pod.id): delete it in the console" }
  }
}
