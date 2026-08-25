"""
The GP model used for trajectory prediction.

One instance models one output axis (x or y). The kernel is an ARD RBF over the
4D feature space [t, x, y, dt], so each of the four input dimensions gets its
own lengthscale, and those lengthscales can be box-constrained to keep the
model from overfitting short recordings.
"""
import gpytorch
import numpy as np
import torch


class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, lengthscaleConstraints):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(
            ard_num_dims=4,
            lengthscale_constraint=lengthscaleConstraints,
            ))

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

    def computeLikelihoods(self, features):
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            features = np.array(features)
            if torch.cuda.is_available():
                features = torch.from_numpy(features).cuda()
            else:
                features = torch.from_numpy(features)
            return self.likelihood(self(features))
