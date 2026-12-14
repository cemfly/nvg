# PC'den Pi'ye gonderir: nvg/ paketi, nvg_v03.py, araclar, model ve (varsa) onnxruntime paketleri.
# Kullanim (proje klasorunde; bu PC'de betik calistirma kapali oldugu icin -ExecutionPolicy Bypass):
#   powershell -ExecutionPolicy Bypass -File .\tools\pi_gonder.ps1            (ya da -Pi rdm@<ip>)
# Not: bu PC'de PowerShell'deki 'ssh' bos bir dosyaya gidiyor; bu yuzden ssh.exe / scp.exe.
param([string]$Pi = "rdm@RDM.local")
$root = Split-Path -Parent $PSScriptRoot

function Invoke-Checked([string]$what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "$what basarisiz (cikis kodu $LASTEXITCODE): Pi acik mi, IP dogru mu?" }
}

Invoke-Checked "klasor" { ssh.exe $Pi "mkdir -p ~/nvg/nvg ~/nvg/tools ~/nvg/models ~/nvg/wheels" }
Invoke-Checked "nvg_v03.py" { scp.exe -q "$root\nvg_v03.py" "${Pi}:~/nvg/" }
Invoke-Checked "nvg/" { scp.exe -q (Get-ChildItem "$root\nvg\*.py", "$root\nvg\*.c").FullName "${Pi}:~/nvg/nvg/" }
Invoke-Checked "tools/" { scp.exe -q (Get-ChildItem "$root\tools\*.py", "$root\tools\*.sh").FullName "${Pi}:~/nvg/tools/" }
$models = Get-ChildItem "$root\models\*.onnx", "$root\models\*.npz" -ErrorAction SilentlyContinue
if ($models) { Invoke-Checked "models/" { scp.exe -q $models.FullName "${Pi}:~/nvg/models/" } }
$wheels = Get-ChildItem "$env:USERPROFILE\.nvg-ai\wheels\*.whl" -ErrorAction SilentlyContinue
if ($wheels) { Invoke-Checked "wheels/" { scp.exe -q $wheels.FullName "${Pi}:~/nvg/wheels/" } }
Invoke-Checked "chmod" { ssh.exe $Pi "chmod +x ~/nvg/tools/*.sh; ls ~/nvg ~/nvg/models" }
Write-Host "gonderildi. Ilk kez: ssh.exe $Pi '~/nvg/tools/pi_kurulum.sh'"
