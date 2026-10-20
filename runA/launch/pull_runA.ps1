# Pull Run A results to the PC. Default: the incremental results/ and logs/ folders (works mid-run, for check-ins).
# -Archive: the /workspace/runA_<tag>_results.tgz written by finish. -Release: touch PULLED so the launcher stops the
# pod immediately instead of waiting out its 20-min window (only after a successful pull).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File pull_runA.ps1 -Tag smoke [-Archive] [-Release]
param([ValidateSet("smoke", "minismoke", "main")][string]$Tag = "smoke", [switch]$Archive, [switch]$Release)
. "$PSScriptRoot\runA_common.ps1"
$info = Read-PodInfo
$dst = Join-Path $Base "runA_results\$Tag"
New-Item -ItemType Directory -Force -Path $dst | Out-Null
if ($Archive) {
  $tgz = Join-Path $dst "runA_${Tag}_results.tgz"
  scp -q @SshOpts -P $info.port "root@$($info.ip):/workspace/runA_${Tag}_results.tgz" $tgz 2>&1
  if (-not (Test-Path $tgz)) { Write-Host "archive not found on the pod (finish not reached yet?)"; exit 1 }
  tar.exe -xzf $tgz -C $dst
  Write-Host ("archive {0:N1} MB extracted to {1}" -f ((Get-Item $tgz).Length / 1MB), $dst)
} else {
  # tar on the pod, one scp: fast and consistent even while stages append
  Invoke-PodSsh $info 'cd /workspace/hva/runA && tar czf /workspace/runA_snapshot.tgz results logs && ls -la /workspace/runA_snapshot.tgz | cut -c1-120'
  $tgz = Join-Path $dst "runA_snapshot.tgz"
  scp -q @SshOpts -P $info.port "root@$($info.ip):/workspace/runA_snapshot.tgz" $tgz 2>&1
  if (-not (Test-Path $tgz)) { Write-Host "snapshot pull failed"; exit 1 }
  tar.exe -xzf $tgz -C $dst
  Write-Host ("snapshot {0:N1} MB extracted to {1}" -f ((Get-Item $tgz).Length / 1MB), $dst)
}
Get-ChildItem (Join-Path $dst "results") -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum |
  ForEach-Object { Write-Host ("{0} files, {1:N1} MB under results" -f $_.Count, ($_.Sum / 1MB)) }
if ($Release) {
  Invoke-PodSsh $info 'cd /workspace/hva/runA && touch PULLED && echo PULLED-touched && sleep 25 && tail -3 logs/progress.txt | cut -c1-160'
}
