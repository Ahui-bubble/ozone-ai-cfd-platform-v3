echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="D:\Program Files\ANSYS Inc\v252\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "D:\Program Files\ANSYS Inc\v252\fluent\ntbin\win64\tell.exe" DESKTOP-PIG5RIS 59063 CLEANUP_EXITING
timeout /t 1
"D:\Program Files\ANSYS Inc\v252\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 3012) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 6520) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 24404) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 4648) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 4860) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 11808)
del "D:\cursor\AI Ozonation platform\Ozone_AI_CFD_Platform\cleanup-fluent-DESKTOP-PIG5RIS-4860.bat"
