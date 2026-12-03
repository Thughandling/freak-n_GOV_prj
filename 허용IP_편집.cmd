@echo off
rem Open the allowed IP list (work\*_IP.txt) in Notepad. ASCII only: cmd reads this file in code page 949.
for %%f in ("%~dp0work\*_IP.txt") do start "" notepad "%%~ff"
