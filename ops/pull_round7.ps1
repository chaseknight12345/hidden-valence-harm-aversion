$ErrorActionPreference = "Continue"
Set-Location C:\Users\chase\valence-runpod
$k = "C:\Users\chase\.ssh\runpod_ed25519"
$o = @("-i", $k, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=25")
$dst = "root@185.216.23.194"
foreach ($t in @("dpo", "sft", "base", "olmo31_on_olmo2text", "olmo31_instruct_fp32", "olmo31_on_olmo2text_fp32")) {
  New-Item -ItemType Directory -Force -Path ".\results_v2\$t" | Out-Null
  foreach ($f in @("summary.json", "results.jsonl", "vector_report.json", "tokenization_report.json")) {
    scp -q @o -P 48721 "${dst}:/workspace/valence/results/$t/$f" ".\results_v2\$t\" 2>&1 | Out-Null
  }
}
scp -q @o -P 48721 "${dst}:/workspace/valence/logs/progress.txt" ".\results_v2\progress_v3.txt" 2>&1 | Out-Null
Get-ChildItem -Recurse .\results_v2\dpo, .\results_v2\sft, .\results_v2\base, .\results_v2\olmo31_on_olmo2text, .\results_v2\olmo31_instruct_fp32, .\results_v2\olmo31_on_olmo2text_fp32 -File | Select-Object FullName, Length, LastWriteTime | Format-Table -AutoSize
