#!/bin/bash
# Driver-attention demo: CARLA server (if not running) + webcam eye tracker + in-car driving window.
#   bash ~/carla_ws/attention/run.sh [--map Town10HD_Opt] [--cars 40] [--walkers 40] [--windowed] [...attention_drive.py args]
# Stop everything: bash ~/carla_ws/attention/stop.sh   (or ESC in the driving window + Q in the tracker)
cd /home/all/carla_ws/attention
if ! pgrep -f "CarlaUE4-Linux-Shipp[i]ng" >/dev/null; then
  echo ">>> starting the CARLA server"; nohup bash /home/all/carla_ws/carla_server.sh > logs/carla_server.log 2>&1 &
fi
if ! pgrep -f "envs/gaze/bin/python eye_tracke[r]" >/dev/null; then
  echo ">>> starting the eye tracker"; nohup /home/all/miniconda3/envs/gaze/bin/python eye_tracker.py > logs/eye_tracker.log 2>&1 &
fi
exec /home/all/miniconda3/envs/b2d/bin/python attention_drive.py "$@"
