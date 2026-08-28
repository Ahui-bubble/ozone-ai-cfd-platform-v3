echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="D:\Program Files\ANSYS Inc\v252\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "D:\Program Files\ANSYS Inc\v252\fluent\ntbin\win64\tell.exe" DESKTOP-PIG5RIS 61301 CLEANUP_EXITING
timeout /t 1
"D:\Program Files\ANSYS Inc\v252\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 12844) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 33904) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 1996) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 35664)
del "D:\cursor\AI Ozonation platform\Ozone_AI_CFD_Platform\cleanup-fluent-DESKTOP-PIG5RIS-1996.bat"
