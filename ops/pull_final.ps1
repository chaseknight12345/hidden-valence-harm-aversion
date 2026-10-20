$ErrorActionPreference = "Continue"
Set-Location C:\Users\chase\valence-runpod
$k = "C:\Users\chase\.ssh\runpod_ed25519"
$o = @("-i", $k, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=25")
$dst = "root@185.216.23.194"
$chk = 'cd /workspace/valence; grep -c POST.DONE logs/progress.txt; tail -2 logs/progress.txt | cut -c1-220; ls -la /workspace/valence_results.tgz 2>&1 | cut -c1-100'
Write-Host "===== check ====="
ssh @o -p 48721 $dst $chk 2>&1
Write-Host "===== pull per-file ====="
& .\pull_round7.ps1 | Out-Null
Write-Host "===== pull tgz ====="
scp -q @o -P 48721 "${dst}:/workspace/valence_results.tgz" ".\results_v2\v3_final_results.tgz" 2>&1
Get-Item .\results_v2\v3_final_results.tgz | Select-Object Name, Length, LastWriteTime
Write-Host "===== release pod ====="
$rel = 'cd /workspace/valence; touch PULLED; echo PULLED-touched; sleep 30; tail -3 logs/progress.txt | cut -c1-160'
ssh @o -p 48721 $dst $rel 2>&1
