"""
Trajectory featurization.

A trajectory segment is an (N, 3) float array of [timestamp, x, y] rows, and a
bundle of segments is a dict mapping a segment id (str) to such an array.

`featurizeData` turns a bundle into the (feature, label) pairs the GP is
trained on. Every training point is

    feature = [t, x, y, dt]     ->     label = [x(t+dt), y(t+dt)]

i.e. "at time t the person was at (x, y); dt seconds later they were at
(x(t+dt), y(t+dt))". Sampling both the t axis and the dt (horizon) axis is
quantized in time *and* in distance, so that standing still contributes a
handful of points rather than thousands.
"""
import copy

import numpy as np

def featurizeData(
        userDataTable=None,
        horizon = None,
        tdQuantization=None,
        tQuantization=0,
        tSquishFactor =1.0,
        tdSquishFactor=1.0,
        timeAxis = 0,
        latAxis = 1,
        lonAxis = 2,
        stretchDataToFitHorizon = True,
        distanceThreshold = 0.2,  # if distance between two points is less than this, then it is not sampled
        maxTimeLeap = 15.0,  # if time leap between two points is more than this, then it is sampled 100%
        ):
    """
    Turn a bundle of trajectory segments into GP training pairs.

    Input: a dict {segmentId: (N, 3) array}, each row [timestamp, x, y], sorted by
    timestamp and expressed relative to the segment onset. `timeAxis`, `latAxis`
    and `lonAxis` select those columns for arrays laid out differently.

    Each output pair says "at time t the person was at (x, y); dt seconds later
    they were at (x(t+dt), y(t+dt))". The t axis is walked with `tQuantization`
    and the dt axis with `tdQuantization`, and on both a point is only taken once
    the walker has also moved `distanceThreshold` metres -- so standing still
    contributes a handful of pairs rather than thousands. `maxTimeLeap` forces a
    sample regardless once that much time has passed, so long pauses are not
    skipped entirely.

    Returns (features, labels), each a dict keyed by the same segment ids:

    features output:
    dataOutF= [ [  t_0,   t_0,   t_0, ...,   t_0,   t_1,   t_1,   t_1, ...,   t_1, ... ,   t_n,   t_n,   t_n, ...,   t_n],
                [  x_0,   x_0,   x_0, ...,   x_0,   x_1,   x_1,   x_1, ...,   x_1, ... ,   x_n,   x_n,   x_n, ...,   x_n],
                [  y_0,   y_0,   y_0, ...,   y_0,   y_1,   y_1,   y_1, ...,   y_1, ... ,   y_n,   y_n,   y_n, ...,   y_n],
                [ dt_0,  dt_1,  dt_2, ...,  dt_j,  dt_0,  dt_1,  dt_2, ...,  dt_j, ... ,  dt_0,  dt_1,  dt_2, ...,  dt_j]
                ]
    labels output
    dataOutL= [ [xdt0_0, xdt0_1, xdt0_2, ..., xdt0_j, xdt1_0, xdt1_1, xdt1_2, ..., xdt1_j, xdtn_0, xdtn_1, xdtn_2, ..., xdtn_j],
                [ydt0_0, ydt0_1, ydt0_2, ..., ydt0_j, ydt1_0, ydt1_1, ydt1_2, ..., ydt1_j, ydtn_0, ydtn_1, ydtn_2, ..., ydtn_j]
                ]
    """
    assert horizon is not None, "horizon is required, in seconds"
    assert 0 < horizon < 60*60, "horizon must be positive and under one hour, in seconds"

    # features    = {}
    # labels      = {}
    # debug1 = {}
    # debug2 = {}
    # debug3 = {}
    # debug4 = {}
    
    # featurizedData  = []
    featurizedFeatureDict = {}
    featurizedLabelDict = {}
    
    # for i in range(dataBundle.shape[0]):                # for each data in the bundle
    for key in userDataTable.keys():
        print(f"featurizing dataset: {key}")

        if stretchDataToFitHorizon:
            print(f"Stretching data to fit horizon={horizon} seconds.")
            timestep            = np.mean(np.diff(userDataTable[key][:,0]))
            timesteps           = np.arange(start=timestep, stop=horizon+timestep, step=timestep)
            lastPointInData     = copy.deepcopy(userDataTable[key][-1,:]).reshape((1,3))
            stretchData         = np.repeat(lastPointInData,timesteps.shape[0],axis = 0)
            stretchData[:,0]    = stretchData[:,0]+timesteps
            print(f"Old data shape: {userDataTable[key].shape}")
            userDataTable[key]  = np.concatenate((userDataTable[key],stretchData),0)
            print(f"New data shape: {userDataTable[key].shape}")
            
        tmpTimeListSource = copy.deepcopy(userDataTable[key][:,timeAxis]).tolist()
        tmpTimeListSorted = copy.deepcopy(tmpTimeListSource)
        tmpTimeListSorted.sort()
        # print(f"sorted timestamp list len: {len(tmpTimeListSorted)}")
        # print(f"unsorted timestamp list len: {len(tmpTimeListSource)}")
        # print(f"{np.where(np.array(tmpTimeListSorted)<0)[0].shape[0]}-many negative values in the list")
        # assert tmpTimeListSource == tmpTimeListSorted, f"time array in the data bundle is not monotonically increasing! (featurizeData)\n\n{tmpTimeListSorted}\n\n{tmpTimeListSource}"
        # print("\n\n",tmpTimeListSorted)
        # print("\n\n",tmpTimeListSource)
        assert tmpTimeListSource == tmpTimeListSorted, f"time array in the data bundle is not monotonically increasing! (featurizeData)"

        featuresTmp   = []
        labelsTmp   = []
        
        lastTimePoint       = 0
        currentTimePoint    = 1000
        lastLatitude       = -1000.0
        lastLongitude      = -1000.0
        td = currentTimePoint - lastTimePoint
        

        for j in range(userDataTable[key].shape[0]):        # for each data point in data
            k = 0
            onset   =  userDataTable[key][j,timeAxis]

            currentTimePoint = userDataTable[key][j,timeAxis]
            currentLat = userDataTable[key][j,latAxis]
            currentLon = userDataTable[key][j,lonAxis]
            td = currentTimePoint-lastTimePoint
            latd = currentLat - lastLatitude
            lond = currentLon - lastLongitude
            if j == 0 or (td>=tQuantization and (abs(latd) >= distanceThreshold or abs(lond) >= distanceThreshold)) or td>=maxTimeLeap:
                lastTimePoint = currentTimePoint
                lastLatitude = currentLat
                lastLongitude = currentLon

                lastHorizonLat = lastLatitude
                lastHorizonLon = lastLongitude
                while (userDataTable[key][j+k,timeAxis] - userDataTable[key][j,timeAxis]) <= horizon:
                    tdd      = userDataTable[key][j+k,timeAxis] - onset    # time difference difference between the prev and the curr
                    currentHorizonLat = userDataTable[key][j+k,latAxis]
                    currentHorizonLon = userDataTable[key][j+k,lonAxis]
                    horizonLatd = currentHorizonLat - lastHorizonLat
                    horizonLond = currentHorizonLon - lastHorizonLon
                    # if tdd == 0 or tdd >= tdQuantization:
                    if tdd == 0 or (tdd >= tdQuantization and (abs(horizonLatd) >= distanceThreshold or abs(horizonLond) >= distanceThreshold)) or tdd>=maxTimeLeap:
                    # if tdd == 0 or (tdd >= tdQuantization and (abs(horizonLatd) >= distanceThreshold or abs(horizonLond) >= distanceThreshold)) or tdd>=maxTimeLeap/2:
                        
                        lastHorizonLat = userDataTable[key][j+k,latAxis]
                        lastHorizonLon = userDataTable[key][j+k,lonAxis]
                        featuresTmp.append([
                            userDataTable[key][j,timeAxis],                               #time
                            userDataTable[key][j,latAxis],                                #lat
                            userDataTable[key][j,lonAxis],                                #lon
                            userDataTable[key][j+k,timeAxis] - userDataTable[key][j,timeAxis],    #dt
                            ])
                        labelsTmp.append([
                            userDataTable[key][j+k,latAxis],                              #latDt
                            userDataTable[key][j+k,lonAxis]                               #lonDt
                        ])
                        onset = userDataTable[key][j+k,timeAxis] 
                    # elif tdd >= tdQuantization:
                    #     featuresTmp.append([
                    #         userDataTable[key][j,timeAxis],                               #time
                    #         userDataTable[key][j,latAxis],                                #lat
                    #         userDataTable[key][j,lonAxis],                                #lon
                    #         userDataTable[key][j+k,timeAxis] - userDataTable[key][j,timeAxis],    #dt
                    #         ])
                    #     labelsTmp.append([
                    #         userDataTable[key][j+k,latAxis],                              #latDt
                    #         userDataTable[key][j+k,lonAxis]                               #lonDt
                    #     ])
                    #     onset = userDataTable[key][j+k,timeAxis] 
                    # elif tdd < tdQuantization:
                    else:
                        pass

                    k += 1
                    if j+k >= userDataTable[key].shape[0]:
                        break
            else:
                pass
        # featurizedData.append(dataPointsTmp)
        featurizedFeatureDict[key] = np.array(featuresTmp)
        featurizedLabelDict[key] = np.array(labelsTmp)
    
    for day in featurizedFeatureDict.keys():
        featurizedFeatureDict[day][:,0] = featurizedFeatureDict[day][:,0]*tSquishFactor
        featurizedFeatureDict[day][:,3] = featurizedFeatureDict[day][:,3]*tdSquishFactor

    print(f"featurizing dataset: {key} -complete-")
    return featurizedFeatureDict, featurizedLabelDict


def loadTrajectories(filename):
    """
    Load a trajectory bundle from a .npz archive.

    Returns a dict {segmentId: (N, 3) array of [timestamp, x, y]}, with the
    segment ids sorted numerically so that "10" follows "9" rather than "1".
    """
    with np.load(filename) as archive:
        keys = sorted(archive.files, key=lambda k: (len(k), k))
        return {key: archive[key] for key in keys}


def saveTrajectories(bundle, filename):
    """
    Write a trajectory bundle out as a .npz archive.

    Produces the format the demos read, for recordings from other sources.
    """
    np.savez_compressed(filename, **{key: np.asarray(value, dtype=float)
                                     for key, value in bundle.items()})
