# Push the Run A code, items, data and tokenizer to the pod's network volume (/workspace/hva), optionally the pulled
# smoke results (-WithResults, for a fresh volume) and Claude's verdict files (-Verdicts), then optionally start a
# launcher (-Start smoke|main). Results already on the volume are never overwritten unless -WithResults is given.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File push_runA.ps1 [-Start smoke|minismoke|main] [-Only redirection]
#        [-WithResults] [-Verdicts]      (-Only redirection: the mini smoke reruns only the J10 refusal direction + calibration)
# "Already running" = logs/launcher.pid (written by launch/lib.sh) names a live process whose command line contains
# launch/ (kill -0 + /proc/<pid>/cmdline). pgrep is not used: it matched this ssh command line itself.
param([ValidateSet("", "smoke", "minismoke", "main")][string]$Start = "", [ValidateSet("", "redirection")][string]$Only = "", [switch]$WithResults, [switch]$Verdicts,
      [string]$ResultsFrom = "C:\Users\chase\valence-runpod\runA_results\smoke\results")
. "$PSScriptRoot\runA_common.ps1"
$info = Read-PodInfo
$stage = Join-Path $Base "runA_push"
Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
$h = Join-Path $stage "hva"
New-Item -ItemType Directory -Force -Path "$h\runA\items", "$h\runA\tok_qwen38", "$h\data\pain_axis" | Out-Null
foreach ($d in @("runa", "launch", "tests")) {
  Copy-Item -Recurse (Join-Path $RunA $d) "$h\runA\$d"
}
Get-ChildItem -Recurse -Directory -Filter "__pycache__" $h | Remove-Item -Recurse -Force
Remove-Item "$h\runA\launch\runA_pod.json" -ErrorAction SilentlyContinue
Copy-Item (Join-Path $RunA "SPEC.md"), (Join-Path $RunA "PLAN.md") "$h\runA\"
Get-ChildItem (Join-Path $RunA "items") -File | Where-Object { $_.Extension -in ".jsonl", ".json" } | Copy-Item -Destination "$h\runA\items\"
foreach ($f in @("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json", "generation_config.json")) {
  Copy-Item (Join-Path $Base "hf_meta\Qwen__Qwen3.8-27B\$f") "$h\runA\tok_qwen38\"
}
Copy-Item -Recurse (Join-Path $Repo "data\corpus") "$h\data\corpus"
Copy-Item (Join-Path $Repo "data\pain_axis\3.1_pain_and_control_datasets.json") "$h\data\pain_axis\"
if ($WithResults) { Copy-Item -Recurse $ResultsFrom "$h\runA\results"; Write-Host "including results from $ResultsFrom" }
$tgz = Join-Path $Base "runA_push.tgz"
Remove-Item $tgz -ErrorAction SilentlyContinue
tar.exe -czf $tgz -C $stage hva
Write-Host ("push archive {0:N1} MB" -f ((Get-Item $tgz).Length / 1MB))
scp -q @SshOpts -P $info.port $tgz "root@$($info.ip):/workspace/runA_push.tgz" 2>&1
$unpack = 'cd /workspace && tar xzf runA_push.tgz && cd hva/runA && mkdir -p logs results && find . -name ''*.sh'' -exec sed -i ''s/\r$//'' {} + && bash -n launch/lib.sh && bash -n launch/smoke.sh && bash -n launch/main.sh && bash -n launch/minismoke.sh && echo SYNTAX_OK && python3 -m py_compile runa/*.py && echo PY_OK && ls items | tr ''\n'' '' '' && echo && df -h /workspace | tail -1'
Invoke-PodSsh $info $unpack
if ($Verdicts) {
  foreach ($rel in @("g12\parser_check_verdict.json", "g3_claude_labels.jsonl")) {   # J10: G3 is automatic; labels feed the agreement report
    $src = Join-Path $ResultsFrom $rel
    if (Test-Path $src) {
      $dst = "/workspace/hva/runA/results/" + ($rel -replace "\\", "/")
      Invoke-PodSsh $info ("mkdir -p " + ($dst.Substring(0, $dst.LastIndexOf("/")))) | Out-Null
      scp -q @SshOpts -P $info.port $src "root@$($info.ip):$dst" 2>&1
      Write-Host "pushed verdict $rel"
    } else { Write-Host "verdict $rel not found under $ResultsFrom" }
  }
}
if ($Start -ne "") {
  $cmd = 'cd /workspace/hva/runA && LP=$(cat logs/launcher.pid 2>/dev/null); if kill -0 ${LP:-999999999} 2>/dev/null && grep -qa launch/ /proc/${LP:-x}/cmdline; then echo ALREADY-RUNNING launcher pid $LP: $(tr ''\0'' '' '' < /proc/$LP/cmdline); else (RUNA_MINISMOKE_ONLY=__ONLY__ nohup bash launch/__START__.sh > logs/nohup___START__.out 2>&1 < /dev/null &); sleep 30; fi; tail -6 logs/progress.txt | cut -c1-200'
  Invoke-PodSsh $info (($cmd -creplace "__START__", $Start) -creplace "__ONLY__", $Only)
}
