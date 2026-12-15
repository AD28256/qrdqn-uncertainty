@echo off
REM Runs the whole experiment in order. Start it from Anaconda Prompt inside the qrdqn-uncertainty folder:
REM     conda activate rlcw
REM     run_all.bat
REM Safe to stop and restart: finished runs are skipped.

python -m pip install --quiet matplotlib || goto :error
echo === 1/5 Baseline training: QR-DQN and DQN, 10 seeds each (about 40 minutes on the author's laptop) ===
python scripts\run_baseline.py || goto :error
echo === 2/5 Baseline analysis: table1_baseline, learning curves ===
python scripts\analyse_baseline.py || goto :error
echo === 3/5 Pilot: choosing perturbation levels ===
python scripts\run_perturbation.py --stage pilot || goto :error
echo === 4/5 Main experiment ===
python scripts\run_perturbation.py --stage main || goto :error
echo === 5/5 Analysis: table2_auroc, hypothesis_test, figures ===
python scripts\analyse_perturbation.py || goto :error
echo.
echo ALL DONE. Main results: results\tables\table1_baseline.md, results\tables\pilot_failure_rates.csv,
echo results\tables\table2_auroc.md, results\tables\hypothesis_test.md and the figures folder.
goto :eof

:error
echo.
echo STOPPED WITH AN ERROR. See the message above.
exit /b 1
