CLASS_NAMES = [
    "constant_velocity",
    "uniform_acceleration",
    "uniform_deceleration",
    "circular",
    "approach_retreat",
    "piecewise",
]

METHODS = [
    "NonLLM",
    "NonLLM_Robust",
    "NonLLM_Canon",
    "A",
    "A_matched",
    "B",
    "C",
    "C_Robust",
    "C_Canon",
    "D",
    "D_Canon",
    "PhysCoT",
    "PhysCoT_Robust",
    "PhysCoT_LoRA",
    "PhysCoT_Canon",
    "PhysCoT_Canon_LoRA",
]

# Standard 20-joint Kinect v1 skeleton parent -> child edges (0-indexed; root = 3 hip center)
KINECT_V1_EDGES = [
    (3, 2), (2, 1), (1, 0),
    (1, 4), (4, 5), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (10, 11),
    (3, 12), (12, 13), (13, 14), (14, 15),
    (3, 16), (16, 17), (17, 18), (18, 19),
]
