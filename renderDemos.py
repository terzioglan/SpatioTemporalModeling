#!/usr/bin/env python
"""
Render the demo videos.

    python renderDemos.py trainingData    # the three routines the model learns
    python renderDemos.py predictions     # live predictions on three unseen days

Both demos read their settings from config_demo.py. Rendering needs ffmpeg on
PATH; `conda env create -f environment.yml` installs one.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")           # render without a display
import matplotlib.animation as animation
import matplotlib.pyplot as plt

import config_demo as CONFIG
from modeling import GPTrainerPredictor, loadTrajectories


def styleAxes(speed):
    """Apply the shared look of both demos to the current axes."""
    plt.text(CONFIG.X_RANGE[1], CONFIG.Y_RANGE[1] - 0.025,
             f"x{int(speed)} speed ",
             fontsize=CONFIG.SPEED_FONT_SIZE, va="top", ha="right")
    plt.xlim(*CONFIG.X_RANGE)
    plt.ylim(*CONFIG.Y_RANGE)
    plt.xlabel("x-coordinates (m)", fontsize=CONFIG.AXIS_LABEL_FONT_SIZE)
    plt.ylabel("y-coordinates (m)", fontsize=CONFIG.AXIS_LABEL_FONT_SIZE)
    plt.grid(True)
    plt.legend(loc="lower right", fontsize=CONFIG.LEGEND_FONT_SIZE)
    plt.xticks(fontsize=CONFIG.AXIS_TICK_FONT_SIZE)
    plt.yticks(fontsize=CONFIG.AXIS_TICK_FONT_SIZE)
    plt.tight_layout()


def makeFigure():
    xRangeMin, xRangeMax = CONFIG.X_RANGE
    yRangeMin, yRangeMax = CONFIG.Y_RANGE
    xFigSize = (xRangeMax - xRangeMin) * CONFIG.FIG_HEIGHT / (yRangeMax - yRangeMin)
    return plt.figure(figsize=(xFigSize, CONFIG.FIG_HEIGHT))


def frameTiming(speed):
    """Return (interval in ms, fps) for the requested playback speed."""
    interval = 1000.0 * CONFIG.ORIGINAL_SAMPLING_RATE * CONFIG.DOWNSAMPLING_FACTOR / speed
    return interval, 1000.0 / interval


def downsample(trajectoryBundle, segmentIds):
    return {segmentId: trajectoryBundle[segmentId][::CONFIG.DOWNSAMPLING_FACTOR]
            for segmentId in segmentIds}


def locateFrame(frameIndex, segmentIds, downsampled):
    """
    Map a global frame index onto (segment index, frame within that segment).

    The demos play their segments back to back, so frame 0 starts the first
    segment and the last frame ends the last one.
    """
    for position, segmentId in enumerate(segmentIds):
        if frameIndex < len(downsampled[segmentId]):
            return position, frameIndex
        frameIndex -= len(downsampled[segmentId])
    lastId = segmentIds[-1]
    return len(segmentIds) - 1, len(downsampled[lastId])


def demoTrainingData(trajectoryBundle, speed):
    """Draw the training routines one after another, keeping finished ones faded."""
    segmentIds = CONFIG.TRAIN_SEGMENTS
    downsampled = downsample(trajectoryBundle, segmentIds)
    interval, fps = frameTiming(speed)

    fig = makeFigure()

    def updateFigure(frameIndex):
        plt.cla()
        active, localIndex = locateFrame(frameIndex, segmentIds, downsampled)
        for position, segmentId in enumerate(segmentIds[:active + 1]):
            trajectory = downsampled[segmentId]
            upTo = localIndex if position == active else len(trajectory)
            plt.plot(trajectory[:upTo, 1], trajectory[:upTo, 2],
                     linewidth=CONFIG.MAIN_LINE_WIDTH,
                     label=CONFIG.SEGMENT_LABELS[segmentId],
                     alpha=1.0 if position == active else 0.5)
        styleAxes(speed)

    frames = sum(len(downsampled[segmentId]) for segmentId in segmentIds)
    return animation.FuncAnimation(fig, updateFigure, frames=frames, interval=interval), fps


def computePredictions(modelHandler, trajectoryBundle, segmentId):
    """
    Replay one unseen day through the model, predicting at every rendered frame.

    At each step the trailing trajectory is rebuilt from the start of the day,
    a prediction is read off, and the trailing points are stripped back out --
    so each prediction sees exactly the data available at that moment.
    """
    trajectory = trajectoryBundle[segmentId]
    segmentOnset = trajectory[0, 0]
    predictions = []

    predictionIndices = range(0, len(trajectory))[::CONFIG.DOWNSAMPLING_FACTOR]
    for step, predictionIndex in enumerate(predictionIndices, start=1):
        observed = trajectory[:min(predictionIndex + 1, len(trajectory) - 1)]
        print(f"\rsegment {segmentId}: predicting {step}/{len(predictionIndices)}",
              end="", flush=True)
        for datapoint in observed:
            modelHandler.handlePointForTrailingTrajectory(
                timestamp    = datapoint[0],
                segmentOnset = segmentOnset,
                xValue       = datapoint[1],
                yValue       = datapoint[2],
                )
        predX, predY, _, _, _ = modelHandler.predictTrajectory(
            observed,
            segmentOnset              = segmentOnset,
            horizon                   = modelHandler.predictionHorizon,
            nHorizonPoints            = modelHandler.nHorizonPoints,
            nTrailingPoints           = CONFIG.N_TRAILING_POINTS,
            computeTrailingPrediction = True,
            debug                     = True,
            )
        modelHandler.clearTrailingTrajectory()
        keepFrom = CONFIG.N_TRAILING_POINTS - CONFIG.PREDICTION_TRAIL_OVERLAP
        predictions.append((predX[keepFrom:], predY[keepFrom:]))

    print()
    return predictions


def demoPredictions(trajectoryBundle, speed):
    """Train on the routine segments, then predict forward through unseen days."""
    modelHandler = GPTrainerPredictor(
        nTensorMax             = CONFIG.N_MAX_TRAINING_TENSOR,
        maxTrainingIter        = CONFIG.MAX_TRAINING_ITERATIONS,
        learningRate           = CONFIG.LEARNING_RATE,

        featurizationHorizon   = CONFIG.FEATURIZATION_HORIZON,
        horizonQuantization    = CONFIG.FEATURIZATION_HORIZON_QUANTIZATION,
        tQuantization          = CONFIG.FEATURIZATION_TIME_AXIS_QUANTIZATION,
        distanceThreshold      = CONFIG.FEATURIZATION_DISTANCE_THRESHOLD,
        maxTimeLeap            = CONFIG.FEATURIZATION_MAX_TIME_LEAP,
        tSquishFactor          = CONFIG.FEATURIZATION_TIME_AXIS_SQUISH_FACTOR,
        tdSquishFactor         = CONFIG.FEATURIZATION_HORIZON_AXIS_SQUISH_FACTOR,

        noiseConstraint        = CONFIG.NOISE_CONSTRAINT,
        lengthscaleConstraints = CONFIG.LENGTHSCALE_CONSTRAINTS,

        predictionHorizon      = CONFIG.PREDICTION_HORIZON,
        nHorizonPoints         = CONFIG.PREDICTION_HORIZON_N_POINTS,

        leverageTrailingTrajectory     = CONFIG.LEVERAGE_TRAILING_TRAJECTORY,
        trailingTrajectoryQuantization = CONFIG.TRAILING_TRAJECTORY_TIME_QUANTIZATION,
        trailingTrajectoryRefreshRate  = CONFIG.TRAILING_TRAJECTORY_REFRESH_RATE,

        startTrainingThread    = False,
        )

    for segmentId in CONFIG.TRAIN_SEGMENTS:
        modelHandler.trainingSegmentQueue.append(segmentId)
        modelHandler.handleIncomingDataSegment({segmentId: trajectoryBundle[segmentId]})
    modelHandler.trainModel()

    testIds = CONFIG.TEST_SEGMENTS
    downsampledTrain = downsample(trajectoryBundle, CONFIG.TRAIN_SEGMENTS)
    downsampledTest  = downsample(trajectoryBundle, testIds)
    predictions = {segmentId: computePredictions(modelHandler, trajectoryBundle, segmentId)
                   for segmentId in testIds}

    interval, fps = frameTiming(speed)
    fig = makeFigure()

    def updateFigure(frameIndex):
        plt.cla()
        for segmentId in CONFIG.TRAIN_SEGMENTS:
            trajectory = downsampledTrain[segmentId]
            plt.plot(trajectory[:, 1], trajectory[:, 2],
                     linewidth=CONFIG.MAIN_LINE_WIDTH,
                     label=CONFIG.SEGMENT_LABELS[segmentId],
                     alpha=0.5)

        active, localIndex = locateFrame(frameIndex, testIds, downsampledTest)
        currentId = testIds[active]
        trajectory = downsampledTest[currentId]
        plt.plot(trajectory[:localIndex, 1], trajectory[:localIndex, 2],
                 linewidth=CONFIG.MAIN_LINE_WIDTH,
                 label=CONFIG.SEGMENT_LABELS[currentId])
        predX, predY = predictions[currentId][localIndex]
        plt.plot(predX, predY, "red",
                 linewidth=CONFIG.MAIN_LINE_WIDTH,
                 label="Prediction")
        styleAxes(speed)

    frames = sum(len(downsampledTest[segmentId]) for segmentId in testIds)
    ani = animation.FuncAnimation(fig, updateFigure, frames=frames, interval=interval)
    return ani, fps, modelHandler


DEMOS = ("trainingData", "predictions")


def main():
    argParser = argparse.ArgumentParser(description=__doc__,
                                        formatter_class=argparse.RawDescriptionHelpFormatter)
    argParser.add_argument("demo", choices=DEMOS,
                           help="which demo video to render")
    argParser.add_argument("--speed", type=float, default=None,
                           help="playback speed multiplier (default: 5 for trainingData, 2 for predictions)")
    argParser.add_argument("--data", type=str, default=CONFIG.TRAJECTORY_FILE,
                           help="trajectory bundle to render")
    argParser.add_argument("--output", type=str, default=None,
                           help="output video path (default: <demo>-x<speed>.mp4)")
    args = argParser.parse_args()

    speed = args.speed if args.speed is not None else CONFIG.DEFAULT_SPEED[args.demo]
    output = args.output if args.output is not None else f"{args.demo}-x{int(speed)}.mp4"

    trajectoryBundle = loadTrajectories(args.data)
    print(f"loaded {len(trajectoryBundle)} trajectory segments from {args.data}")

    modelHandler = None
    if args.demo == "trainingData":
        ani, fps = demoTrainingData(trajectoryBundle, speed)
    else:
        ani, fps, modelHandler = demoPredictions(trajectoryBundle, speed)

    print(f"rendering animation to {output} ...")
    ani.save(output, writer="ffmpeg", fps=fps)
    print(f"wrote {output} ({os.path.getsize(output)} bytes)")

    if modelHandler is not None:
        modelHandler.exit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
