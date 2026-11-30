@echo off
rem pii-gate command line (status, me add, scan, set, train)
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
py -3 -X utf8 -m piigate %*
