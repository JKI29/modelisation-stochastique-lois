param(
    [int]$Port = 8501
)

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

python -m streamlit run app/app.py --server.port $Port