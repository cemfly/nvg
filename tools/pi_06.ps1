# PC'den Pi'ye 0.6: ~/nvg06'ya gonderir (eski ~/nvg'ye dokunmaz), sonra istenen adimi calistirir.
#   powershell -ExecutionPolicy Bypass -File .\tools\pi_06.ps1            gonder + olc
#   ... -Adim dene     yeni surumu calistir       ... -Adim geri     eskiye don
#   ... -Adim kalici   acilista yeni surum        ... -Adim gonder   yalniz gonder
param([string]$Adim = "olc", [string]$Pi = "rdm@RDM.local", [string]$Ek = "")
$root = Split-Path -Parent $PSScriptRoot

function Invoke-Checked([string]$what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "$what basarisiz (cikis kodu $LASTEXITCODE): Pi acik mi, adres dogru mu? (-Pi rdm@<ip>)" }
}

if ($Adim -in "olc", "gonder", "dene") {
    Invoke-Checked "klasor" { ssh.exe $Pi "mkdir -p ~/nvg06/nvg ~/nvg06/tools ~/nvg06/models && ln -sfn ~/nvg/.venv ~/nvg06/.venv" }
    Invoke-Checked "nvg_v03.py" { scp.exe -q "$root\nvg_v03.py" "${Pi}:~/nvg06/" }
    Invoke-Checked "nvg/" { scp.exe -q (Get-ChildItem "$root\nvg\*.py", "$root\nvg\*.c").FullName "${Pi}:~/nvg06/nvg/" }
    Invoke-Checked "tools/" { scp.exe -q (Get-ChildItem "$root\tools\*.py", "$root\tools\*.sh").FullName "${Pi}:~/nvg06/tools/" }
    Invoke-Checked "models/" { scp.exe -q (Get-ChildItem "$root\models\*.npz", "$root\models\*.onnx").FullName "${Pi}:~/nvg06/models/" }
    Invoke-Checked "chmod" { ssh.exe $Pi "chmod +x ~/nvg06/tools/*.sh" }
    Write-Host "gonderildi: ~/nvg06"
}
if ($Adim -ne "gonder") { ssh.exe $Pi "sh ~/nvg06/tools/pi_06.sh $Adim $Ek" }
