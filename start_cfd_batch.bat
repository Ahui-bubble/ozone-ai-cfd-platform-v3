@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
set PYTHONUNBUFFERED=1
python "%~dp0src\module1_cfd\start_batch_detached.py" %*
echo.
echo 已在独立进程启动. 日志: logs\cfd_batch_*.log
echo 结果: data\database\cfd_batch_results.csv 与 预计算结果文件.html
exit /b 0
