# Status of the running Run A launcher: progress tail, current stage log, GPU, disks, processes, done markers.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File status_runA.ps1 [-Lines 12]
param([int]$Lines = 12)
. "$PSScriptRoot\runA_common.ps1"
$info = Read-PodInfo
$cmd = 'cd /workspace/hva/runA; echo --- progress ---; tail -NLINES logs/progress.txt | cut -c1-220; echo --- blocks ---; ls results/blocks 2>/dev/null | tr ''\n'' '' ''; echo; echo --- markers ---; ls DONE PULLED HARDCAP /workspace/STOP 2>/dev/null; echo --- gpu ---; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; echo --- disk ---; df -h / /workspace | tail -2; echo --- procs ---; pgrep -af ''launch/[s]moke.sh|launch/[m]inismoke.sh|launch/[m]ain.sh|runa.cl[i]'' < /dev/null | cut -c1-160; echo --- errors ---; grep -il traceback logs/*.log < /dev/null | head -5; date -u'
Write-Host "===== $($info.name) $($info.id) ($($info.ip):$($info.port), $($info.dc)) ====="
Invoke-PodSsh $info ($cmd -replace "NLINES", $Lines)
