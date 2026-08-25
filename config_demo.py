"""
Every setting used to produce the demo videos.
"""
import pathlib

import gpytorch

# DATA ########################################################################
# Resolved against this file, so the demos run from any working directory.
TRAJECTORY_FILE = str(pathlib.Path(__file__).parent / "data" / "demoTrajectories.npz")

# Segments the model is trained on, and the segments it is then asked to
# predict. Each of the three routines appears twice: one repetition to train
# on, a later one to predict.
TRAIN_SEGMENTS = ["1", "3", "5"]
TEST_SEGMENTS  = ["2", "4", "6"]

SEGMENT_LABELS = {
    "1": "Day 1, CounterClockWise",
    "3": "Day 2, CW-Pause-CCW",
    "5": "Day 3, CW-LongPause-CW",
    "2": "Current Day, CCW",
    "4": "Current Day, CW-Pause-CCW",
    "6": "Current day, CW-LongPause-CW",   # lowercase "day" as in the published video
}

# FEATURIZATION ###############################################################
FEATURIZATION_HORIZON                    = 20.0  # (s) how far into the future a training pair reaches
FEATURIZATION_HORIZON_QUANTIZATION       = 1.0   # (s) how finely to quantize that horizon
FEATURIZATION_TIME_AXIS_QUANTIZATION     = 1.0   # (s) how finely to subsample the time axis
FEATURIZATION_DISTANCE_THRESHOLD         = 0.5   # (m) how far apart two sampled points must be
FEATURIZATION_MAX_TIME_LEAP              = 10.0  # (s) sample regardless once this much time has passed
FEATURIZATION_TIME_AXIS_SQUISH_FACTOR    = 1.0   # scaling factor for the time axis
FEATURIZATION_HORIZON_AXIS_SQUISH_FACTOR = 1.0   # scaling factor for the horizon axis

# TRAINING ####################################################################
N_MAX_TRAINING_TENSOR   = 8_000  # cap on datapoints held in the training tensors
MAX_TRAINING_ITERATIONS = 100    # Adam steps per head
LEARNING_RATE           = 0.1
NOISE_CONSTRAINT        = gpytorch.constraints.GreaterThan(0.2)  # helps prevent overfitting
LENGTHSCALE_CONSTRAINTS = {"lat": None, "lon": None}             # per-head ARD lengthscale bounds

# PREDICTION ##################################################################
PREDICTION_HORIZON          = 10.0  # (s) how far ahead to predict
PREDICTION_HORIZON_N_POINTS = 100   # points along the predicted path

LEVERAGE_TRAILING_TRAJECTORY          = True  # condition on the path walked so far
TRAILING_TRAJECTORY_TIME_QUANTIZATION = 0.2   # (s) subsampling of the trailing trajectory
TRAILING_TRAJECTORY_REFRESH_RATE      = 1.0   # (s) how often trailing points enter the tensors
N_TRAILING_POINTS                     = 20    # trailing points fed to the predictor
PREDICTION_TRAIL_OVERLAP              = 5     # trailing points kept on screen behind the prediction

# RENDERING ###################################################################
DOWNSAMPLING_FACTOR   = 10    # animate (and predict at) every 10th recorded sample
ORIGINAL_SAMPLING_RATE = 0.01 # (s) the tracker sampled at 100 Hz

X_RANGE = (0.5, 6.0)
Y_RANGE = (-3.1, 0.1)
FIG_HEIGHT = 9.0

LEGEND_FONT_SIZE     = 14
AXIS_TICK_FONT_SIZE  = 12
AXIS_LABEL_FONT_SIZE = 16
SPEED_FONT_SIZE      = 14
MAIN_LINE_WIDTH      = 3

# Playback speed each demo was published at.
DEFAULT_SPEED = {"trainingData": 5.0, "predictions": 2.0}
