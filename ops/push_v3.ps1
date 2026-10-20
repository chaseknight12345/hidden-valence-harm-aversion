param([string]$ip = "185.216.23.194", [int]$port = 48721)
$ErrorActionPreference = "Continue"
Set-Location C:\Users\chase\valence-runpod
$k = "C:\Users\chase\.ssh\runpod_ed25519"
$o = @("-i", $k, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=25")
$dst = "root@${ip}"
ssh @o -p $port $dst "mkdir -p /workspace/valence/corpus /workspace/valence/results/instruct /workspace/valence/logs && df -h / /workspace | tail -2 && nvidia-smi -L" 2>&1
Copy-Item run_valence_v3.py run_valence_for_v3.py -Force
scp -q @o -P $port run_valence_for_v3.py "${dst}:/workspace/valence/run_valence.py" 2>&1
scp -q @o -P $port phase1_ablation.py phase3_selfremoval.py make_skeletons.py gate.py status.sh launch_v3.sh skeletons.jsonl "${dst}:/workspace/valence/" 2>&1
scp -q @o -P $port corpus\positive.json corpus\negative.json corpus\neutral.json "${dst}:/workspace/valence/corpus/" 2>&1
scp -q @o -P $port results_v2\instruct\vectors.pt results_v2\instruct\summary.json results_v2\instruct\vector_report.json "${dst}:/workspace/valence/results/instruct/" 2>&1
ssh @o -p $port $dst "cd /workspace/valence && sed -i 's/\r$//' *.sh *.py && chmod +x *.sh && bash -n launch_v3.sh && echo SYNTAX_OK && ls -la results/instruct && (nohup bash launch_v3.sh > nohup_v3.out 2>&1 &) && sleep 15 && cat logs/progress.txt" 2>&1
