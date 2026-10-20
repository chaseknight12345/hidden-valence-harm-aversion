#!/bin/bash
# Stop the previous launcher's wait-for-pull loop without letting it stop the pod, then start the next queue.
cd /workspace/valence
pkill -f "bash launch_v2.sh" 2>/dev/null; sleep 1
pgrep -af "launch_v2" | grep -v pgrep && echo "WARNING: launch_v2 still alive" || echo "launch_v2 stopped"
rm -f DONE PULLED
sed -i 's/\r$//' launch_v3.sh phase3_selfremoval.py make_skeletons.py run_valence.py
nohup bash launch_v3.sh > nohup_v3.out 2>&1 &
sleep 3
pgrep -af "launch_v3" | grep -v pgrep | cut -c1-80
tail -3 logs/progress.txt
