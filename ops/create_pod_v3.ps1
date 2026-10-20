$ErrorActionPreference = "Continue"
Set-Location C:\Users\chase\valence-runpod
$key = (Get-Content C:\Users\chase\.runpod\config.toml | Select-String "apikey").Line -replace "apikey = '", "" -replace "'", ""
$envJson = (@{ RUNPOD_API_KEY = $key; HF_HOME = "/root/hf"; HF_HUB_ENABLE_HF_TRANSFER = "1" } | ConvertTo-Json -Compress)
$envArg = $envJson -replace '"', '\"'
$gpu = if ($args.Count -ge 1) { $args[0] } else { "NVIDIA A100-SXM4-80GB" }
$name = if ($args.Count -ge 2) { $args[1] } else { "valence-v3" }
Write-Host "creating pod $name on $gpu (160 GB local container disk, 10 GB volume)"
.\runpodctl.exe pod create --name $name `
  --image "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404" `
  --gpu-id "$gpu" --cloud-type SECURE `
  --container-disk-in-gb 160 --volume-in-gb 10 --volume-mount-path /workspace `
  --ports "22/tcp" --env "$envArg" `
  --wait --wait-timeout 12m 2>&1 | Tee-Object -FilePath pod_create_v3.json
