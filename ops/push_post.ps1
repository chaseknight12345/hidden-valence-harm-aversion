$ErrorActionPreference = "Continue"
Set-Location C:\Users\chase\valence-runpod
$k = "C:\Users\chase\.ssh\runpod_ed25519"
$o = @("-i", $k, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=25")
$dst = "root@185.216.23.194"
Copy-Item run_valence_v3.py run_valence_for_v3.py -Force
scp -q @o -P 48721 run_valence_for_v3.py "${dst}:/workspace/valence/run_valence.py" 2>&1
scp -q @o -P 48721 launch_post.sh "${dst}:/workspace/valence/launch_post.sh" 2>&1
$start = 'cd /workspace/valence; sed -i ''s/\r$//'' launch_post.sh run_valence.py; bash -n launch_post.sh && echo post-syntax-ok; python -c ''import ast;ast.parse(open("run_valence.py").read());print("rv-syntax-ok")''; grep -c fp32_forward run_valence.py; mkdir -p results/olmo31_on_olmo2text; echo ''{"skipped": "bf16 run superseded by olmo31_on_olmo2text_fp32"}'' > results/olmo31_on_olmo2text/summary.json; nohup bash launch_post.sh > nohup_post.out 2>&1 & sleep 3; pgrep -af ''launch_pos[t]|launch_ladde[r]'' | cut -c1-80; tail -3 logs/progress.txt | cut -c1-200; grep -E ''session [0-9]+/160'' logs/run_dpo.log < /dev/null | tail -1 | cut -c1-120'
ssh @o -p 48721 $dst $start 2>&1
