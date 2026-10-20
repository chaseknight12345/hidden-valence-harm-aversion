$ErrorActionPreference = "Continue"
Set-Location C:\Users\chase\valence-runpod
$k = "C:\Users\chase\.ssh\runpod_ed25519"
$o = @("-i", $k, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=25")
$dst = "root@185.216.23.194"
scp -q @o -P 48721 launch_ladder.sh "${dst}:/workspace/valence/launch_ladder.sh" 2>&1
$start = 'cd /workspace/valence; sed -i ''s/\r$//'' launch_ladder.sh; bash -n launch_ladder.sh && echo syntax-ok; pgrep -af ''launch_[a-z0-9]*.sh'' | grep -v pgrep || echo no-launcher-running; nohup bash launch_ladder.sh > nohup_ladder.out 2>&1 & sleep 25; pgrep -af ''launch_ladde[r]'' | grep -v pgrep | cut -c1-80; tail -4 logs/progress.txt | cut -c1-160; df -h / | tail -1'
ssh @o -p 48721 $dst $start 2>&1
