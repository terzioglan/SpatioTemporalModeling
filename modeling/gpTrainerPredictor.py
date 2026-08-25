"""
Trajectory model: incremental training and rollout prediction.

`GPTrainerPredictor` holds two GP heads -- "lat" for the x axis and "lon" for
the y axis -- over the shared 4D feature space [t, x, y, dt] produced by
`dataHandling.featurizeData`.

Two things go into the training tensors:

  * whole past segments, handed in via `handleIncomingDataSegment`, which are
    featurized and appended once the segment has been tagged for training; and
  * the *trailing trajectory* -- the path the person has walked so far today --
    fed point by point through `handlePointForTrailingTrajectory` with dt=0.
    These points condition the GP on where the person actually is right now,
    and `clearTrailingTrajectory` strips them back out when the day ends.

`predictTrajectory` then rolls the model forward: it takes the current pose,
repeats it across a grid of dt values spanning the prediction horizon, and
reads off the posterior mean of each head to get a predicted path.

Training can run either synchronously via `trainModel` or on the background
thread started by `__init__`, which watches for segments queued by
`submitSegmentForTraining`.
"""
import copy
import time
from threading import Thread

import gpytorch
import numpy as np
import torch

from .dataHandling import featurizeData
from .models import ExactGPModel

torch.set_default_dtype(torch.float64)

MODEL_STATUS_ENUM = {
    "-1": "UNSET",
    "0" : "REQUESTS_TRAINING",
    "1" : "READY",
    "2" : "TRAINING",
}


class GPTrainerPredictor(object):
    """
    Two-head exact GP over [t, x, y, dt] -> [x(t+dt), y(t+dt)].

    Note that ideally you'd want to learn noise and lengthscale parameters
    first using a full cycle (segment) of data, and only recompute the
    covariance matrix when a genuinely useful new datapoint arrives.
    """
    def __init__(
            self,
            modelModule             = ExactGPModel,
            
            maxTrainingIter         = 50,
            nTensorMax              = 400,
            learningRate = 0.1,
            noiseConstraint         = None,
            lengthscaleConstraints = None,
            featurizationHorizon    = 2.0,
            horizonQuantization     = None,
            tQuantization           = None,
            distanceThreshold       = 0.2,
            maxTimeLeap             = 15.0, # (s) maximum time leap between two consecutive points in the trajectory.
            tSquishFactor           = 1.0,
            tdSquishFactor          = 1.0,
            # horizonQuantFactor      = 5.8823,
            horizonQuantFactor      = None,

            predictionHorizon               = 2.0,
            nHorizonPoints = 2,
            leverageTrailingTrajectory      = True,
            trailingTrajectoryQuantization  = 1.0,
            trailingTrajectoryRefreshRate   = 5.0,
            
            startTrainingThread     = True,
            ):
        ##################################################
        # PARAMETERS #####################################
        assert ((
            horizonQuantFactor is not None) and (horizonQuantization is None)) or ((
            horizonQuantFactor is None) and (horizonQuantization is not None
            )), "Provide either an exact quantization or a quantization factor. Not Both." 
        self.featurizationHorizon            = featurizationHorizon
        if horizonQuantization == None:
            self.horizonQuantFactor = horizonQuantFactor
            self.horizonQuant       = featurizationHorizon/horizonQuantFactor
        else: 
            self.horizonQuant       = horizonQuantization
            self.horizonQuantFactor = featurizationHorizon/horizonQuantization

        self.noiseConstraint    = noiseConstraint
        if lengthscaleConstraints is None:
            lengthscaleConstraints = {"lat": None, "lon": None}
        self.lengthscaleConstraints = lengthscaleConstraints
        self.tQuantization      = tQuantization
        self.distanceThreshold = distanceThreshold
        self.maxTimeLeap      = maxTimeLeap # (s) maximum time leap between two consecutive points in the trajectory.
        self.tSquishFactor      = tSquishFactor
        self.tdSquishFactor     = tdSquishFactor
        self.nTensorMax         = nTensorMax
        # to sample a point or to not sample a point:
        # self.confidenceIntervalUpperThreshold   = 0.5
        self.logLikelihoodLowerThreshold        = -0.5
        # training stopping criteria
        self.maxTrainingIterations  = maxTrainingIter
        self.learningRate = learningRate
        # self.maxConfidenceInterval  = 0.500
        self.predictionHorizon              = predictionHorizon
        self.nHorizonPoints = nHorizonPoints
        self.leverageTrailingTrajectory     = leverageTrailingTrajectory
        self.trailingTrajectoryQuantization = trailingTrajectoryQuantization
        self.trailingTrajectoryRefreshRate  = trailingTrajectoryRefreshRate
        self.trailingTrajectoryLastT        = 0.0   # when was the last trail point added to the tensors?
        self.trailingTrajectoryLastRefreshT = 0.0   # when was the last trail point added to the tensors?
        self.trailPointsStartIndex          = -1    # at which index the trail points were started to be added to the tensors? 
                                                    # Need this index to delete previous trail points once a new segment is received.  
        self.trail                          = np.empty((1,3))
        self.trailInitialized               = False
        self.trailQueue                     = np.empty((1,3))
        self.trailQueueInitialized          = False
        ##################################################
        ##################################################
        #################################
        # RAW DATA CONTAINERS ###########       
        self.rawDataBySegment= {}
        # self.rawlabelSetBySegment  = {}
        # # i decided not to do the containers below as they are already in tensors,
        # # and it doesn't make sense to keep them in a by-segment fashion.
        # self.featureSetBySegment   = {}
        # self.labelSetBySegment     = {}
        #################################
        #################################
        ######################################################################
        # MODEL AND TENSOR CONTAINERS ########################################
        self.models             = {}
        self.likelihoods        = {}
        self.heads              = ["lat", "lon"]
        self.headAxesEnum       = {"lat":0, "lon":1}
        self.modelModule        = modelModule
        ######################################################################

        if torch.cuda.is_available(): torch.set_default_device('cuda')
        for head in self.heads:
            self.likelihoods[head]  = gpytorch.likelihoods.GaussianLikelihood(
            # noise_constraint=gpytorch.constraints.LessThan(0.001),
            # noise_constraint=None,
            noise_constraint=self.noiseConstraint,
            # noise=torch.tensor(10),
            )
            if torch.cuda.is_available():
                self.likelihoods[head] = self.likelihoods[head].cuda()
            # self.likelihoods[head].noise =torch.tensor(0.01)
        # self.likelihood = gpytorch.likelihoods.GaussianLikelihood(
        # # noise_constraint=gpytorch.constraints.LessThan(0.001),
        # # noise=torch.tensor(10),
        # )
        # likelihood.noise =torch.tensor(0.0001)

        self.X = torch.tensor([])
        self.Y = {}
        for head in self.heads:
            self.Y[head] = torch.tensor([])
        ######################################################################
        ######################################################################
        #####################################################
        # STATE FLAGS: ######################################
        self.modelsInitialized  = False
        # self.unseenDataInTrainingTensors = False
        self.dataInitialized    = False
        self.modelStatus        = -1
        self.nTrain             = 0
        self.untrainedDataInTensors = False
        self.trainingSegmentQueue = []
        self.trainingLive       = False
        # self.trainingInProgress = False
        # self.trainingThreadInitializied = False
        # self.trainingThreadUsedOnce     = False
        self.trainingStartTrigger       = False
        self.gracefulExit               = False
        #####################################################
        #####################################################
        # TRAINING THREAD ###########################
        self.trainingThread = Thread(
            target = self.trainingLoop,
            )
        if startTrainingThread:
            self.trainingThread.start()
            print("Training thread started.")
        #############################################

        print(f"GP class initialized.\n -Featurization horizon:\t{self.featurizationHorizon} \n -Horizon quantization:\t{self.horizonQuant} \n -Prediction horizon:\t{self.predictionHorizon}")

    def submitSegmentForTraining(
            self,
            segments,
            ):
        assert len(segments.keys())==1, f"this function can only handle one segment ({type(self).__name__})"
        print(f"model handler received a new trajectory segment")
        self.handleIncomingDataSegment(segments)
        
        # trainingPrerequisite = len(self.rawDataBySegment.keys()) == 2
        # trainingPrerequisite = len(self.rawDataBySegment.keys()) == 4
        # trainingPrerequisite = len(self.rawDataBySegment.keys()) <= 4
        # trainingPrerequisite = len(self.rawDataBySegment.keys()) <= 2
        # trainingPrerequisite = False
        # trainingPrerequisite = (self.nTrain<2 and self.Y["lat"].shape[0] <= self.nTensorMax)
        trainingPrerequisite = self.untrainedDataInTensors
        if trainingPrerequisite:
            self.modelStatus = 0
            print(f"model status updated: {MODEL_STATUS_ENUM[str(self.modelStatus)]}")
            self.trainingStartTrigger = True
   
    def handleIncomingDataSegment(
            self,
            dataSegment,
            timeAxis = 0,
            # samplingMethod = "random",
            ):
        """
        Take in one recorded segment and, if it has been tagged for training,
        featurize it into the training tensors.

        A segment is tagged by putting its id in `trainingSegmentQueue`. Points
        are stored relative to the segment onset, so every segment starts at
        t=0. The raw segment is kept in `rawDataBySegment` either way.
        """
        assert len(dataSegment.keys()) == 1, f"this function can only handle one segment ({type(self).__name__})"
        
        localSegment = copy.deepcopy(dataSegment)
        segmentOnset = localSegment[list(localSegment.keys())[0]][0,0]
        localSegment[list(localSegment.keys())[0]][:,0] -= segmentOnset
        
        key = list(dataSegment.keys())[-1]
        if key in self.trainingSegmentQueue:
            if not self.trainingLive:
                if self.Y["lat"].shape[0]<=self.nTensorMax:
                    # AFTER ########################################################
                    (features, labels)          = featurizeData(
                        localSegment,
                        horizon         = self.featurizationHorizon,
                        tdQuantization  = self.horizonQuant,

                        tQuantization   = self.tQuantization,
                        distanceThreshold = self.distanceThreshold,
                        maxTimeLeap     = self.maxTimeLeap,
                        tSquishFactor   = self.tSquishFactor,
                        tdSquishFactor  = self.tdSquishFactor,
                        
                        timeAxis=0,
                        latAxis=1,
                        lonAxis=2,
                        )
                    if self.Y["lat"].shape[0]+labels[list(labels.keys())[0]].shape[0]<=self.nTensorMax:
                        if not self.trainingLive:
                            self.loadFeaturesLabelsToTensors(features[list(features.keys())[0]],labels[list(labels.keys())[0]])
                            while key in self.trainingSegmentQueue:
                                self.trainingSegmentQueue.remove(key)
                            self.untrainedDataInTensors = True
                        else:
                            print("live training!, not touching the tensors.")
                    else:
                        print("too many data points in the model tensors!, not storing the new ones.")
                else:
                    print("too many data points in the model tensors!, not storing the new ones.")
            else:
                print("live training!, not touching the tensors.")
        else:
            print("Segment not tagged for training.")

        self.loadRawSegmentsToDatabase(localSegment)
        
    def loadRawSegmentsToDatabase(
            self,
            segments,
            ):
        for segmentID in segments.keys():
            self.rawDataBySegment[segmentID]    = segments[segmentID]

    def loadFeaturesLabelsToTensors(
            self,
            features,
            labels,
            ):
        self.X = torch.cat((self.X,torch.tensor(features)), axis=0).clone().detach()
        for head in self.heads:
            self.Y[head] = torch.cat((self.Y[head],torch.tensor(labels[:,self.headAxesEnum[head]])), axis=0).clone().detach()
        
        if self.modelsInitialized:
            print("loading new tensors to the existing model")
            for head in self.heads:
                self.models[head].set_train_data(inputs = self.X, targets = self.Y[head], strict=False)
        
        # print(f"{self.nPerSegment} new datapoints supposedly added to training tensors. X.size: {self.X.shape}")
        print(f"{labels.shape[0]} new datapoints supposedly added to training tensors. X.size: {self.X.shape}")
        for head in self.heads:
            print(f"Y {head} head size: {self.Y[head].shape}")
        return labels.shape[0]
  
    def trainingLoop(
            self,
            ):
        try:
            while(True):
                if self.trainingStartTrigger:
                    self.modelStatus = 2
                    print(f"model status updated: {MODEL_STATUS_ENUM[str(self.modelStatus)]}")
                    while(self.trailInitialized):
                        print("waiting for the trail to be cleared")
                        time.sleep(1.0)
                    self.trainModel()
                    self.trainingStartTrigger = False
                    self.untrainedDataInTensors = False
                elif self.gracefulExit:
                    break
                else:
                    # print("waiting for next training request")
                    time.sleep(2.0)
        except:
            pass
        finally:
            return -1
    
    def trainModel(
            self,
            nTrain = None,
            targetHead = None,
            ):
        self.trainingLive = True
        self.modelStatus = 2
        print(f"model status updated: {MODEL_STATUS_ENUM[str(self.modelStatus)]}")
        # print(self.X.shape)
        # self.clearTrailingTrajectory()
        # if self.trailQueueInitialized or self.trailInitialized:
        #     self.clearTrailingTrajectory()

        if not self.modelsInitialized:
            for head in self.heads:
                self.models[head] = self.modelModule(self.X, self.Y[head], self.likelihoods[head], self.lengthscaleConstraints[head])
                if torch.cuda.is_available():
                    print(f"cuda available. running {head} head on gpu")
                    self.models[head] = self.models[head].cuda()
            self.modelsInitialized = True
            print(f"models initialized ({type(self).__name__})")

        for head in self.heads:
            self.models[head].train()
            self.likelihoods[head].train()

            mll         = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihoods[head], self.models[head])
            # optimizer   = torch.optim.Adam(self.models[head].parameters(), lr=0.1)  # Includes GaussianLikelihood parameters
            optimizer   = torch.optim.Adam(self.models[head].parameters(), lr=self.learningRate)  # Includes GaussianLikelihood parameters

            training_iter = self.maxTrainingIterations if (nTrain is None) else nTrain

            print(f"training model for head: {head}")
            tic = time.time()
            for i in range(training_iter):
                # Zero gradients from previous iteration
                optimizer.zero_grad()
                # Output from model
                output = self.models[head](self.X)
                # Calc loss and backprop gradients    
                loss = -mll(output, self.Y[head])
                loss.backward()
                if i%10==0:
                    print(
                        'Iter %d/%d - Loss: %.3f   lengthscales: %.3f, %.3f, %.3f, %.3f, noise: %.3f' % (
                        i + 1, training_iter, loss.item(),
                        # self.model.covar_module.base_kernel.lengthscale,
                        # self.model.likelihood.noise.item()
                        self.models[head].covar_module.base_kernel.lengthscale.tolist()[0][0],
                        self.models[head].covar_module.base_kernel.lengthscale.tolist()[0][1],
                        self.models[head].covar_module.base_kernel.lengthscale.tolist()[0][2],
                        self.models[head].covar_module.base_kernel.lengthscale.tolist()[0][3],
                        self.models[head].likelihood.noise.item()
                    ))
                optimizer.step()
            toc = time.time()
            print(
                    'Iter %d/%d - Loss: %.3f, lengthscales: %.3f, %.3f, %.3f, %.3f, noise: %.3f, elapsed: %.3f' % (
                    i + 1, training_iter, loss.item(),
                    self.models[head].covar_module.base_kernel.lengthscale.tolist()[0][0],
                    self.models[head].covar_module.base_kernel.lengthscale.tolist()[0][1],
                    self.models[head].covar_module.base_kernel.lengthscale.tolist()[0][2],
                    self.models[head].covar_module.base_kernel.lengthscale.tolist()[0][3],
                    self.models[head].likelihood.noise.item(),
                    (toc-tic)
                ))
            # Get into evaluation (predictive posterior) mode
            self.models[head].eval()
            self.likelihoods[head].eval()
        print(f"models for {self.models.keys()} trained ({type(self).__name__})")
        
        # self.trainingInProgress = False
        self.modelStatus        = 1
        print(f"model status updated: {MODEL_STATUS_ENUM[str(self.modelStatus)]}")
        self.nTrain            += 1
        print(f"Model Status: {self.modelStatus}, nTrain: {self.nTrain}")
        self.trainingLive = False
        return -1

    def handlePointForTrailingTrajectory(
            self, 
            timestamp,
            segmentOnset,
            xValue,
            yValue
            ):
        if (timestamp) > self.trailingTrajectoryQuantization + self.trailingTrajectoryLastT:
            self.trailingTrajectoryLastT = timestamp
            # add to to-be-appended list
            if not self.trailQueueInitialized:
                self.trailQueue[0,0] = timestamp-segmentOnset
                self.trailQueue[0,1] = xValue
                self.trailQueue[0,2] = yValue
                self.trailQueueInitialized = True
            else:
                self.trailQueue = np.concatenate((self.trailQueue,np.full((1, 3), [timestamp-segmentOnset, xValue, yValue])))
            
            if not self.trailInitialized:
                self.trail[0,0] = timestamp-segmentOnset
                self.trail[0,1] = xValue
                self.trail[0,2] = yValue
                self.trailInitialized = True
            else:
                self.trail = np.concatenate((self.trail,np.full((1, 3), [timestamp-segmentOnset, xValue, yValue])))
            

        if (timestamp-self.trailingTrajectoryLastRefreshT) > self.trailingTrajectoryRefreshRate and self.trailInitialized:
            if self.trailPointsStartIndex == -1:
                self.trailPointsStartIndex = self.X.shape[0]
            # print("refreshing")
            # add the to-be-appended to the tensors
            dataSegment = np.concatenate((self.trailQueue,np.zeros((self.trailQueue.shape[0],1))),axis = 1)
            headAxes = {'lat':1,'lon':2}
            self.X = torch.cat((self.X,torch.tensor(dataSegment)), axis=0).clone().detach()
            for head in self.heads:
                self.Y[head] = torch.cat((self.Y[head],torch.tensor(dataSegment[:,headAxes[head]])), axis=0).clone().detach()
            
            if self.modelsInitialized:
                for head in self.heads:
                    self.models[head].set_train_data(inputs = self.X, targets = self.Y[head], strict=False)
        
            # clear to-be-appended list
            self.trailQueue = np.empty((1,3))
            self.trailQueueInitialized = False
            self.trailingTrajectoryLastRefreshT = timestamp

    def clearTrailingTrajectory(self,):
        '''
        called on each new segment
        '''
        # deleting trail data from the tensors
        if self.trailPointsStartIndex != -1:
            self.X = self.X[:self.trailPointsStartIndex,:]
            for head in self.heads:
                self.Y[head] = self.Y[head][:self.trailPointsStartIndex]
            if self.modelsInitialized:
                for head in self.heads:
                    self.models[head].set_train_data(inputs = self.X, targets = self.Y[head], strict=False)
        self.trailQueue = np.empty((1,3))
        self.trailQueueInitialized = False
        self.trail = np.empty((1,3))
        self.trailInitialized = False
        self.trailPointsStartIndex      = -1
        self.trailingTrajectoryLastT    = 0.0
        self.trailingTrajectoryLastRefreshT    = 0.0

    def predictTrajectory(
            self,
            currentSegment,
            segmentOnset,
            horizon = 2.0,
            nHorizonPoints = 20,
            nTrailingPoints = 20,
            computeTrailingPrediction = False,
            debug = False,
            ):
        """
        Predict where the person goes over the next `horizon` seconds.

        Returns (predX, predY, features) clipped to the horizon points. With
        `debug=True` it instead returns (predX, predY, features, latPosterior,
        lonPosterior) *unclipped*, so the caller also sees the model's fit over
        the trailing trajectory and can read off confidence regions.
        """
        localCurrentState           = copy.deepcopy(currentSegment[-1])
        localCurrentState[0]        = localCurrentState[0] - segmentOnset
        tdPoints                    = np.arange(0,horizon+horizon/(nHorizonPoints-1), horizon/(nHorizonPoints-1))
        stretchedLocalCurrentState  = np.resize(localCurrentState, (tdPoints.shape[0],localCurrentState.shape[0]))
        leadingPredPoints           = np.concatenate((stretchedLocalCurrentState,tdPoints.reshape(-1,1)),axis = 1)
        
        if self.trailInitialized and computeTrailingPrediction:
            predTrailLength = min(nTrailingPoints,self.trail.shape[0])
            trailingPredPoints          = np.concatenate((self.trail[-predTrailLength:,:],np.zeros((predTrailLength,1))),axis = 1)
            predPoints                  = np.concatenate((trailingPredPoints,leadingPredPoints),axis = 0) 
        else:
            predPoints = leadingPredPoints
        
        pred_lat = self.models["lat"].computeLikelihoods(predPoints)
        pred_lon = self.models["lon"].computeLikelihoods(predPoints)
        # print(predPoints.shape)
        if not debug:
            if torch.cuda.is_available():
                return (
                    pred_lat.mean[-self.nHorizonPoints:].cpu().numpy(),
                    pred_lon.mean[-self.nHorizonPoints:].cpu().numpy(),
                    predPoints[-self.nHorizonPoints:,:])
            else:
                return (pred_lat.mean[-self.nHorizonPoints:].numpy(),
                        pred_lon.mean[-self.nHorizonPoints:].numpy(),
                        predPoints[-self.nHorizonPoints:,:])
        elif debug:
            if torch.cuda.is_available():
                return (
                    pred_lat.mean.cpu().numpy(),
                    pred_lon.mean.cpu().numpy(),
                    predPoints,
                    pred_lat,
                    pred_lon)
            else:
                return (
                    pred_lat.mean.numpy(),
                    pred_lon.mean.numpy(),
                    predPoints,
                    pred_lat,
                    pred_lon)

    def exit(self,):
        """Stop the background training thread, if one was ever started."""
        self.gracefulExit = True
        if not self.trainingThread.is_alive():
            return
        print("joining training thread...")
        self.trainingThread.join()
        print("...training thread joined the party.")              
