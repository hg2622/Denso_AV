#!/bin/bash
# Just the webcam eye-tracking app (debug window + UDP gaze stream on port 5600).
cd /home/all/carla_ws/attention && exec /home/all/miniconda3/envs/gaze/bin/python eye_tracker.py "$@"
