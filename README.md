# SpatioTemporalModeling

Supplementary material for the paper *Spatio-Temporal Human Behavior Modeling
for Opportunistic Health Interventions with Mobile Robots*.

This repository contains the trajectory model from the paper (featurization,
training, and prediction) together with the recorded trajectory segments and
the scripts that render the demo videos from them.

## What the model does

A person moving through a room is tracked as a stream of `[timestamp, x, y]`
samples. One day of movement is a *segment*. Given a few past segments, the
model predicts where the person will be over the next several seconds.

Each training pair is built by looking forward from a moment in a past segment:

```
feature = [t, x, y, dt]     ->     label = [x(t+dt), y(t+dt)]
```

so a single recorded point contributes many pairs, one per future offset `dt`
along the featurization horizon. Two exact GPs with ARD-RBF kernels are fit
over that shared 4D feature space, one for the `x` axis and one for `y`.

At prediction time the current pose is repeated across a grid of `dt` values
spanning the prediction horizon, and the posterior mean of each head is read
off to give a predicted path. The path walked *so far today*, the trailing
trajectory, is folded into the conditioning set with `dt=0` before predicting,
so the prediction is anchored to where the person actually is, and stripped
back out again afterwards.

## Layout

```
modeling/
    dataHandling.py         featurization, and loading/saving trajectory bundles
    models.py               the ARD-RBF exact GP, one instance per output axis
    gpTrainerPredictor.py   GPTrainerPredictor: training tensors, training, prediction
config_demo.py              every setting the demo videos were rendered with
renderDemos.py              renders the demo videos
data/
    demoTrajectories.npz    the recorded segments the demos use
```

## Installation

```bash
conda env create -f environment.yml
conda activate spatiotemporal
```

or, into an existing Python 3.10 environment:

```bash
pip install -r requirements.txt
```

Rendering video needs **ffmpeg** on `PATH`. The conda environment above
installs one; otherwise `apt install ffmpeg` or equivalent. A CUDA GPU is used
automatically when available, and everything runs on CPU when it is not.

## Reproducing the demo videos

```bash
git clone https://github.com/terzioglan/SpatioTemporalModeling.git
cd SpatioTemporalModeling

python renderDemos.py trainingData    # -> trainingData-x5.mp4
python renderDemos.py predictions     # -> predictions-x2.mp4
```

`python renderDemos.py --help` lists the options.

`trainingData` replays the three routines the model is trained on. `predictions`
trains the model on those routines and then replays three *unseen* days, drawing
the predicted path in red at every frame.

Both accept `--speed` (playback multiplier, baked into the on-screen label),
`--output`, and `--data`. The published videos were rendered at the default
speeds; `python renderDemos.py predictions --speed 3` gives the x3 variant.

## The data

`data/demoTrajectories.npz` holds six trajectory segments, each an `(N, 3)`
array of `[timestamp, x, y]` with timestamps in seconds and coordinates in
metres. They are three walking routines, each walked twice: `1` and `2` are
counter-clockwise; `3` and `4` clockwise, pause, counter-clockwise; `5` and
`6` clockwise, long pause, clockwise.

The demos train on the first repetition of each routine (`1`, `3`, `5`) and
predict on the second (`2`, `4`, `6`).

These were recorded with a waist-mounted HTC Vive Tracker 3.0 sampled at 100 Hz,
then trimmed to the routine. To use your own recordings, build a
`{segmentId: (N, 3) array}` dict and write it out with
`modeling.saveTrajectories`.

## Using the model directly

```python
from modeling import GPTrainerPredictor, loadTrajectories
import config_demo as CONFIG

trajectories = loadTrajectories("./data/demoTrajectories.npz")

model = GPTrainerPredictor(
    featurizationHorizon = CONFIG.FEATURIZATION_HORIZON,
    horizonQuantization  = CONFIG.FEATURIZATION_HORIZON_QUANTIZATION,
    tQuantization        = CONFIG.FEATURIZATION_TIME_AXIS_QUANTIZATION,
    predictionHorizon    = CONFIG.PREDICTION_HORIZON,
    nHorizonPoints       = CONFIG.PREDICTION_HORIZON_N_POINTS,
    startTrainingThread  = False,
    )

for segmentId in ["1", "3", "5"]:
    model.trainingSegmentQueue.append(segmentId)
    model.handleIncomingDataSegment({segmentId: trajectories[segmentId]})
model.trainModel()

today = trajectories["2"]
segmentOnset = today[0, 0]
for timestamp, x, y in today[:500]:
    model.handlePointForTrailingTrajectory(
        timestamp=timestamp, segmentOnset=segmentOnset, xValue=x, yValue=y)

predX, predY, features = model.predictTrajectory(
    today[:500], segmentOnset=segmentOnset,
    horizon=model.predictionHorizon, nHorizonPoints=model.nHorizonPoints)
```

Set `startTrainingThread=True` to train on a background thread instead: feed
segments through `submitSegmentForTraining`, which queues them and lets the
training loop pick them up without blocking data acquisition.

## Citation

Yunus Terzioglu, Zhi Tan, and Timothy Bickmore. "Spatio-Temporal Human Behavior
Modeling for Opportunistic Health Interventions with Mobile Robots." *IEEE
International Conference on Robot and Human Interactive Communication (RO-MAN)*,
2026.

```bibtex
@inproceedings{terzioglu2026spatiotemporal,
  title     = {Spatio-Temporal Human Behavior Modeling for Opportunistic Health
               Interventions with Mobile Robots},
  author    = {Terzioglu, Yunus and Tan, Zhi and Bickmore, Timothy},
  booktitle = {IEEE International Conference on Robot and Human Interactive
               Communication (RO-MAN)},
  year      = {2026},
}
```
