@echo off
rem Double-clique sur ce fichier pour lancer l'assistant (laisse la fenetre ouverte).
cd /d "%~dp0"
start "" http://127.0.0.1:3210
".venv\Scripts\python.exe" -m app.main
pause
