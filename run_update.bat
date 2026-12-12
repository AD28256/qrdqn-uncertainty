@echo off
REM Feedback update (12 Dec 2026). Run from the qrdqn-uncertainty folder after: conda activate rlcw
echo === 1/4 Replaying test episodes to record states, checking best_model.zip (a few minutes) ===
python scripts\replay_states.py || goto :error
echo === 2/4 Physical baselines and within-episode AUROC ===
python scripts\analyse_states.py || goto :error
echo === 3/4 Re-drawing Figure 2 with bootstrap intervals ===
python scripts\analyse_perturbation.py || goto :error
echo === 4/4 Re-making Table 3 with fixed bootstrap seed ===
python scripts\analyse_intervention.py || goto :error
echo.
echo ALL DONE. Send Claude these files from results\tables: table4_physical_timing.md, physical_timing_tests.md,
echo replay_check.md, saved_vs_best_models.md, table3_intervention.md, and figures\fig4_example_episode.png
goto :eof
:error
echo STOPPED WITH AN ERROR. Take a screenshot and send it to Claude.
exit /b 1
