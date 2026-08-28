echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="D:\Program Files\ANSYS Inc\v252\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "D:\Program Files\ANSYS Inc\v252\fluent\ntbin\win64\tell.exe" DESKTOP-PIG5RIS 64815 CLEANUP_EXITING
timeout /t 1
"D:\Program Files\ANSYS Inc\v252\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 25540) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 18180) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 11632) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 18840) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 27760) 
if /i "%LOCALHOST%"=="DESKTOP-PIG5RIS" (%KILL_CMD% 25052)
del "D:\cursor\AI Ozonation platform\Ozone_AI_CFD_Platform\cleanup-fluent-DESKTOP-PIG5RIS-27760.bat"
