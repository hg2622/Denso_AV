"""Stand-in for DTPP's common_utils, which imports the nuPlan devkit (metrics, scenario builders, nuBoard) that is not
needed for inference. The model files only take these constants from it (`from common_utils import *`).
Vehicle values are nuPlan's Pacifica parameters, which the released model was trained with."""
T = 8            # [s] planning horizon
DT = 0.1         # [s] time interval
LENGTH = 4.049   # [m] front length (rear axle to front bumper)
WHEEL_BASE = 3.089
WIDTH = 2.297
MAX_LEN = 120    # [m] max path length
REAR_LENGTH = 1.127
CAR_LENGTH = 5.176
