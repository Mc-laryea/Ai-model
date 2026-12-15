# Windows setup helper for the AI Model face-recognition project
$ErrorActionPreference = "Stop"
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
Write-Host "Setup complete. Activate with: .\.venv\Scripts\Activate.ps1"
Write-Host "Then copy confirmed face crops into dataset\known_faces\<Identity> and run: python main.py enroll"
