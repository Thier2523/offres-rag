Set-Location $PSScriptRoot
Start-Process 'http://127.0.0.1:3210'
& "$PSScriptRoot\.venv\Scripts\python.exe" -m app.main
