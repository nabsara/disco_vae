# coding=utf-8
# Copyright 2018 The DisentanglementLib Authors.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import h5py
import numpy as np

from disentanglement_lib.data.ground_truth.ground_truth_data import GroundTruthData
from disentanglement_lib.data.ground_truth.util import SplitDiscreteStateSpace


# SHAPES3D_PATH = os.path.join("data", '3dshapes.h5')

class Shapes3D(GroundTruthData):
  """Shapes3D dataset.

  The data set was originally introduced in "Disentangling by Factorising".

  The ground-truth factors of variation are:
  0 - floor color (10 different values)
  1 - wall color (10 different values)
  2 - object color (10 different values)
  3 - object size (8 different values)
  4 - object type (4 different values)
  5 - azimuth (15 different values)
  """

  def __init__(self, db_path: str, latent_factor_indices: None, factor_sizes: None):
    # data = h5py.File(SHAPES3D_PATH, 'r')
    data = h5py.File(db_path, 'r')
    # images = data["images"].value
    # labels = data["labels"].value
    images = data['images'][()]
    labels = data["labels"][()]
    n_samples = 480000
    self.images = (images.reshape([n_samples, 64, 64, 3]).astype(np.float32) / 255.)
    features = labels.reshape([n_samples, 6])
    # self.factor_sizes = [10, 10, 10, 8, 4, 15]
    # self.latent_factor_indices = list(range(6))
    if latent_factor_indices is None:
      latent_factor_indices = list(range(6))
    self.latent_factor_indices = latent_factor_indices
    self.full_factor_sizes = [10, 10, 10, 8, 4, 15]
    if factor_sizes is not None:
      self.factor_sizes = factor_sizes
    else:
      self.factor_sizes = self.full_factor_sizes
    self.num_total_factors = features.shape[1]
    self.state_space = SplitDiscreteStateSpace(self.factor_sizes, self.latent_factor_indices)
    self.factor_bases = np.prod(self.factor_sizes) / np.cumprod(self.factor_sizes)

  @property
  def num_factors(self):
    return self.state_space.num_latent_factors

  @property
  def factors_num_values(self):
    return self.factor_sizes

  @property
  def observation_shape(self):
    return [64, 64, 3]

  def sample_factors(self, num, random_state):
    """Sample a batch of factors Y."""
    return self.state_space.sample_latent_factors(num, random_state)

  def sample_observations_from_factors(self, factors, random_state):
    all_factors = self.state_space.sample_all_factors(factors, random_state)
    indices = np.array(np.dot(all_factors, self.factor_bases), dtype=np.int64)
    return self.images[indices]
