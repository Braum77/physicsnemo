#!/bin/bash
echo "--- killing duplicate batch (PID 54 tree) ---"
pkill -TERM -P 54 2>&1
kill -TERM 54 2>&1
sleep 2
echo "--- killing any remaining engine/starter procs to fully stop both batches ---"
pkill -9 -f engine_linux64_gf 2>&1
pkill -9 -f starter_linux64_gf 2>&1
pkill -9 -f run_simulations.py 2>&1
sleep 2
echo "--- remaining processes ---"
ps aux | grep -E 'python|starter_linux|engine_linux' | grep -v grep
echo "--- done ---"
