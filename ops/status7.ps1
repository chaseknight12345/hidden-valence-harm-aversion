$ErrorActionPreference = "Continue"
Set-Location C:\Users\chase\valence-runpod
$k = "C:\Users\chase\.ssh\runpod_ed25519"
$o = @("-i", $k, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=25")
$v3 = 'cd /workspace/valence; echo --- progress ---; tail -6 logs/progress.txt | cut -c1-220; echo --- download.log ---; tail -2 logs/download.log < /dev/null | cut -c1-200; echo --- run logs ---; for t in dpo sft base olmo31_on_olmo2text; do [ -f logs/run_$t.log ] && { echo "[$t]"; grep -E ''session [0-9]+/|vector|loaded|Error|error'' logs/run_$t.log < /dev/null | tail -2 | cut -c1-200; }; done; ls results | tr ''\n'' '' ''; echo; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h / | tail -1; pgrep -af ''launch_ladde[r]|run_valenc[e]'' | cut -c1-100'
Write-Host "===== V3 (185.216.23.194:48721) ====="
ssh @o -p 48721 root@185.216.23.194 $v3 2>&1
Write-Host "===== V2 (should be stopped) ====="
ssh @o -p 11718 -o ConnectTimeout=8 root@154.54.102.53 "tail -1 /workspace/valence/logs/progress.txt" 2>&1
