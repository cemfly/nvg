# PC'den Pi'ye 0.6: ~/nvg06'ya gonderir (eski ~/nvg'ye dokunmaz), adimi calistirir, olcum sonucunu PC'ye indirir.
#   powershell -ExecutionPolicy Bypass -File .\tools\pi_06.ps1 -Adim <adim> [-Sure <sn>] [-Ek "--set ad=deger"]
# Sirayla: olc, olcum, olcum05, spi, halka, kayit, uzun (sonra al), dene, geri, kalici. Anlatim: docs/OLCUM.md
#   gonder  yalniz gonderir      al  son olcumu indirir      ozet  son olcumun ozetini gosterir
param([ValidateSet("olc", "olcum", "olcum05", "spi", "halka", "kayit", "uzun", "ozet", "al", "dene", "geri", "kalici", "gonder")][string]$Adim = "olc",
      [int]$Sure = 0, [string]$Pi = "rdm@RDM.local", [string]$Ek = "")
$root = Split-Path -Parent $PSScriptRoot

function Invoke-Checked([string]$what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "$what basarisiz (cikis kodu $LASTEXITCODE): Pi acik mi, adres dogru mu? (-Pi rdm@<ip>)" }
}

if ($Adim -notin "geri", "kalici", "ozet", "al") {
    Invoke-Checked "klasor" { ssh.exe $Pi "mkdir -p ~/nvg06/nvg ~/nvg06/tools ~/nvg06/models && ln -sfn ~/nvg/.venv ~/nvg06/.venv" }
    Invoke-Checked "nvg_v03.py" { scp.exe -q "$root\nvg_v03.py" "${Pi}:~/nvg06/" }
    Invoke-Checked "nvg/" { scp.exe -q (Get-ChildItem "$root\nvg\*.py", "$root\nvg\*.c").FullName "${Pi}:~/nvg06/nvg/" }
    Invoke-Checked "tools/" { scp.exe -q (Get-ChildItem "$root\tools\*.py", "$root\tools\*.sh").FullName "${Pi}:~/nvg06/tools/" }
    Invoke-Checked "models/" { scp.exe -q (Get-ChildItem "$root\models\*.npz", "$root\models\*.onnx").FullName "${Pi}:~/nvg06/models/" }
    Invoke-Checked "chmod" { ssh.exe $Pi "chmod +x ~/nvg06/tools/*.sh" }
    Write-Host "gonderildi: ~/nvg06"
}
if ($Adim -eq "gonder") { return }
if ($Adim -ne "al") {
    $sn = if ($Sure -gt 0) { "$Sure" } else { "" }
    ssh.exe $Pi "sh ~/nvg06/tools/pi_06.sh $Adim $sn $Ek"
}
if ($Adim -in "olcum", "olcum05", "kayit", "al") {
    $son = ssh.exe $Pi "ls -td ~/nvg_olcum/*/ 2>/dev/null | head -n 1"
    if (-not $son) { throw "Pi'de olcum bulunamadi" }
    $hedef = Join-Path $root ("olcum\{0}_{1}" -f (Get-Date -Format "yyyy-MM-dd_HHmm"), $Adim)
    New-Item -ItemType Directory -Force (Split-Path $hedef) | Out-Null
    Invoke-Checked "indirme" { scp.exe -q -r "${Pi}:$($son.Trim().TrimEnd('/'))" $hedef }
    Write-Host "PC'de: $hedef"
    if (Test-Path "$hedef\ham.npz") {
        $py = "$env:USERPROFILE\.nvg-ai\venv313\Scripts\python.exe"
        Invoke-Checked "kiyas" { & $py "$root\tools\kiyas.py" "$hedef\ham.npz" }
        Start-Process "$hedef\kiyas.html"
    }
}
