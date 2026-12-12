@echo off
cd /d "%~dp0"
title Biometric Sentinel - Master Launcher
echo =====================================================================
echo   Starting Biometric Sentinel (Production Real-Time Web Platform)
echo =====================================================================
echo.

powershell -NoProfile -Command "$c = New-Object System.Net.Sockets.TcpClient; try { $c.Connect('127.0.0.1', 5000); $c.Close(); exit 0 } catch { exit 1 }"
if errorlevel 1 (
    echo [1/2] Starting High-Speed Camera ^& eKYC Server on port 5000...
    start "Biometric Camera Server (Port 5000)" cmd /k python server.py
) else (
    echo [1/2] Camera ^& eKYC Server already running on port 5000.
)

powershell -NoProfile -Command "$c = New-Object System.Net.Sockets.TcpClient; try { $c.Connect('127.0.0.1', 8501); $c.Close(); exit 0 } catch { exit 1 }"
if errorlevel 1 (
    echo [2/2] Starting Streamlit Portal on port 8501...
    start "Streamlit Portal (Port 8501)" cmd /k python -m streamlit run app.py --server.port 8501 --server.headless true
) else (
    echo [2/2] Streamlit Portal already running on port 8501.
)

echo.
echo Waiting for AI engines to initialize...
powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { $p5 = $false; $p8 = $false; try { $c = New-Object System.Net.Sockets.TcpClient; $c.Connect('127.0.0.1', 5000); $c.Close(); $p5 = $true } catch {}; try { $c = New-Object System.Net.Sockets.TcpClient; $c.Connect('127.0.0.1', 8501); $c.Close(); $p8 = $true } catch {}; if ($p5 -and $p8) { Write-Host 'Both portals are READY!'; exit 0 }; Start-Sleep -Seconds 1 }; Write-Host 'Timed out waiting for ports.'; exit 1"

echo Opening Biometric Sentinel Web Portals in browser...
start http://localhost:8501
start http://localhost:5000
echo Done!
pause
