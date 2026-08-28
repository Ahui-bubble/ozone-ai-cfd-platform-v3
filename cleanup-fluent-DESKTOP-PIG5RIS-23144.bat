echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="D:\Program Files\ANSYS Inc\v252\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "D:\Program Files\ANSYS Inc\v252\fluent\ntbin\win64\tell.exe" DESKTOP-PIG5RIS 60582 CLEANUP_EXITING
timeout /t 1
"D:\Program Files\ANSYS Inc\v252\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 35368) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 36576) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 23144) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 22452)
del "D:\cursor\AI Ozonation platform\Ozone_AI_CFD_Platform\cleanup-fluent-DESKTOP-PIG5RIS-23144.bat"
