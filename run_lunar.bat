@echo off
REM LunarLander extension (see PREREGISTRATION_lunarlander.md). Run from the qrdqn-uncertainty folder after: conda activate rlcw
REM Safe to stop and run again: finished training runs and tested models are skipped.
echo === 1/4 Training 10 seeds x QR-DQN and DQN on LunarLander-v3 (about 3-4 hours) ===
python scripts\run_baseline.py --config configs\lunar_baseline.yml || goto :error
echo === 2/4 Pilot: choosing shift levels from failure rates (about 10-20 min) ===
if not exist configs\lunar_levels.yml python scripts\lunar_test.py --stage pilot || goto :error
echo === 3/4 Main test: all models, all chosen conditions (about 30-60 min) ===
python scripts\lunar_test.py --stage main || goto :error
echo === 4/4 Analysis ===
python scripts\lunar_analyse.py || goto :error
echo.
echo ALL DONE. Send Claude the files results\tables\lunar_*.md and figures\lunar_fig_*.png
goto :eof
:error
echo STOPPED WITH AN ERROR. Take a screenshot and send it to Claude.
exit /b 1
