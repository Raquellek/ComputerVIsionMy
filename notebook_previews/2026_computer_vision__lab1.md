# 2026_computer_vision/lab1.ipynb

Source notebook: [`2026_computer_vision/lab1.ipynb`](../2026_computer_vision/lab1.ipynb)

## Cell 1

```python
import numpy as np

num_students = 4
num_assignments = 5

# (a) class grades matrix үүсгэх
ndarray = np.arange(num_students * num_assignments).reshape(num_students, num_assignments)

# (b) Jolie-ийн бүх дүн (оюутны индекс 2) -> мөр
jolie_grades = ndarray[2, :]   # эсвэл ndarray[2]

# (c) PSet 4 (даалгаврын индекс 4) -> багана (slice ашиглав)
pset4_grades = ndarray[:, 4:5]  # 2D хэлбэрээр авах (slice)
# хэрвээ 1D болгож авах бол: ndarray[:, 4]

print("ndarray=\n", ndarray)
print("Jolie grades=", jolie_grades)
print("PSet4 grades (slice)=\n", pset4_grades)
```

## Cell 2

```python
import numpy as np
import matplotlib.pyplot as plt

num_keypoints = 7
num_joints = 5


# All Z's in one plane, but makes it easier to see XYZ vs Start/end
keypoint_positions = np.array(
    [
        [0, 1, 0], #Head
        [0, 0, 0], #Torso
        [1, 0, 0], #Right Arm
        [-1, 0, 0], #Left Arm
        [0, -1, 0], #Lower ,Torso
        [1, -2, 0], #Right Leg
        [-1, -2, 0] #Left Leg
    ]
)

#   O
#  _|_
#   |
#  /\
joints = np.array([
    # Head to torso
    [0, 1],
    # Torso to Right arm
    [1, 2],
    # Torso to Left Arm
    [1, 3],
    # Torso to Lower Torso
    [3, 4],
    # Lower Torso to Right Leg
    [4, 5],
    # Lower Torso to Left Leg
    [4, 6]
])


# Write your solution below.


# (a) Joint эхлэл/төгсгөлийн position матрицууд (num_joints, 3)
num_joints = joints.shape[0]               # <- өгөгдөлтэйгээ тааруулна
start_idx = joints[:, 0]                   # (num_joints,)
end_idx   = joints[:, 1]                   # (num_joints,)

joint_starts = keypoint_positions[start_idx]   # (num_joints, 3)
joint_ends   = keypoint_positions[end_idx]     # (num_joints, 3)

# (b) Displacement (end - start) (num_joints, 3)
joint_displacements = joint_ends - joint_starts

# (c) Displacement бүрийн урт (magnitude) (num_joints,)
joint_lengths = np.linalg.norm(joint_displacements, axis=1)

print("joint_starts:\n", joint_starts)
print("joint_ends:\n", joint_ends)
print("joint_displacements:\n", joint_displacements)
print("joint_lengths:\n", joint_lengths)

# (d) Сүлжээг дүрслэх (XY хавтгай дээр)
plt.figure(figsize=(5, 5))
plt.scatter(keypoint_positions[:, 0], keypoint_positions[:, 1])

# keypoint index-үүдийг бичих
for i, (x, y, z) in enumerate(keypoint_positions):
    plt.text(x + 0.05, y + 0.05, str(i), fontsize=10)

# joints-ийг шугамаар холбох
for s, e in joints:
    xs = [keypoint_positions[s, 0], keypoint_positions[e, 0]]
    ys = [keypoint_positions[s, 1], keypoint_positions[e, 1]]
    plt.plot(xs, ys)

plt.axhline(0, linewidth=0.5)
plt.axvline(0, linewidth=0.5)
plt.gca().set_aspect('equal', adjustable='box')
plt.title("Pose graph (XY)")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()
```

