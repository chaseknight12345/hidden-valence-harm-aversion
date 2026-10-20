$ErrorActionPreference = "Continue"
Set-Location C:\Users\chase\valence-runpod
$k = "C:\Users\chase\.ssh\runpod_ed25519"
$o = @("-i", $k, "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL", "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=10")
Write-Host "v3:"; ssh @o -p 48721 root@185.216.23.194 "echo STILL-UP" 2>&1
Write-Host "v2:"; ssh @o -p 11718 root@154.54.102.53 "echo STILL-UP" 2>&1
$cfg = Get-Content "$env:USERPROFILE\.runpod\config.toml" -ErrorAction SilentlyContinue | Select-String "apikey"
if ($cfg) {
  $key = ($cfg -split "'")[1]
  try {
    $r = Invoke-RestMethod -Uri "https://rest.runpod.io/v1/pods" -Headers @{ Authorization = "Bearer $key" } -Method Get
    $r | ForEach-Object { "{0} {1} {2} gpu={3}" -f $_.id, $_.name, $_.desiredStatus, $_.gpuCount }
  } catch { Write-Host "pods API: $($_.Exception.Message)" }
}
