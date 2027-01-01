# Copyright 2021 The MediaPipe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Static contours adapted from MediaPipe 0.10.21 python/solutions/face_mesh_connections.py.

Keep only the paths used by the editor, expressed as runs of adjacent vertices.
Importing even the upstream constants initializes drawing_utils and the font cache.
The startup tests compare every edge with the installed dependency.
"""

from itertools import pairwise

FACEMESH_NUM_LANDMARKS = 468


def _edges(*paths: tuple[int, ...]) -> frozenset[tuple[int, int]]:
    return frozenset(edge for path in paths for edge in pairwise(path))


FACEMESH_LIPS = _edges(
    (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291),
    (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291),
    (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308),
    (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308),
)
FACEMESH_LEFT_EYE = _edges(
    (263, 249, 390, 373, 374, 380, 381, 382, 362),
    (263, 466, 388, 387, 386, 385, 384, 398, 362),
)
FACEMESH_LEFT_IRIS = _edges((474, 475, 476, 477, 474))
FACEMESH_LEFT_EYEBROW = _edges((276, 283, 282, 295, 285), (300, 293, 334, 296, 336))
FACEMESH_RIGHT_EYE = _edges(
    (33, 7, 163, 144, 145, 153, 154, 155, 133),
    (33, 246, 161, 160, 159, 158, 157, 173, 133),
)
FACEMESH_RIGHT_EYEBROW = _edges((46, 53, 52, 65, 55), (70, 63, 105, 66, 107))
FACEMESH_RIGHT_IRIS = _edges((469, 470, 471, 472, 469))
