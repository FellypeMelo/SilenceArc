$ErrorActionPreference = "Stop"
Write-Host "=== SilenceArc: Configuracao de Microfone Virtual ===" -ForegroundColor Cyan

if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    Write-Host "[ERRO] winget nao encontrado. Instale manualmente VB-Cable: https://vb-audio.com/Cable/" -ForegroundColor Red
    Read-Host "Pressione Enter para sair"
    exit 1
}

Write-Host "[INFO] Instalando VB-Audio Virtual Cable via winget..."
winget install --id VB-Audio.Cable --exact --accept-package-agreements --accept-source-agreements
if ($LASTEXITCODE -ne 0) {
    Write-Host "[AVISO] winget retornou codigo $LASTEXITCODE. Verifique se ja esta instalado ou reinicie o app." -ForegroundColor Yellow
} else {
    Write-Host "[OK] VB-Audio Virtual Cable instalado! Clique em 'Atualizar Dispositivos' no SilenceArc." -ForegroundColor Green
    Write-Host "     No Discord/OBS/Meet, selecione: 'CABLE Output (VB-Audio Virtual Cable)' como microfone." -ForegroundColor Green
}
Read-Host "Pressione Enter para fechar"
