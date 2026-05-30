import os
import cv2
import numpy as np
import trimesh

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.glb")

# Маркерын талын урт (метрээр)
MARKER_LENGTH = 0.05  # 5 см гэж үзье


# -------------------
# GLB МОДЕЛЬ
# -------------------
def load_glb_as_mesh(path, max_faces=80000):
    if not os.path.exists(path):
        raise FileNotError(path)

    loaded = trimesh.load(path)

    if isinstance(loaded, trimesh.Scene):
        if hasattr(loaded, "to_geometry"):
            geoms = loaded.to_geometry()
            if isinstance(geoms, (list, tuple)):
                mesh = trimesh.util.concatenate(geoms)
            else:
                mesh = geoms
        else:
            mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded

    mesh = mesh.copy()
    mesh.apply_translation(-mesh.centroid)

    # scale-ийг marker-т тааруулах
    extents = mesh.extents
    max_extent = extents.max()
    target_size = MARKER_LENGTH * 0.8
    scale = target_size / max_extent
    mesh.apply_scale(scale)

    # Хэт олон face байвал санамсаргүй цөөлөх
    if mesh.faces.shape[0] > max_faces:
        idx = np.random.choice(mesh.faces.shape[0], max_faces, replace=False)
        mesh.faces = mesh.faces[idx]

    return mesh


# -------------------
# 3D -> 2D проекц
# -------------------
def draw_mesh_on_frame(frame, mesh, rvec, tvec, camera_matrix, dist_coeffs):
    verts = mesh.vertices.astype(np.float32)
    faces = mesh.faces

    img_pts, _ = cv2.projectPoints(
        verts, rvec, tvec, camera_matrix, dist_coeffs
    )
    img_pts = img_pts.reshape(-1, 2)

    for f in faces:
        pts = img_pts[f].astype(np.int32).reshape(-1, 1, 2)
        cv2.fillConvexPoly(frame, pts, (180, 180, 180))
        cv2.polylines(frame, [pts], True, (0, 0, 0), 1)

    return frame


def main():
    print("[INFO] GLB модель уншиж байна...")
    mesh = load_glb_as_mesh(MODEL_PATH, max_faces=80000)
    print("[INFO] vertices:", mesh.vertices.shape[0],
          "faces:", mesh.faces.shape[0])

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Камер нээгдсэнгүй")
        return

    # ----- ArUco dictionary / parameters (ШИНЭ API) -----
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    print("[INFO] ESC дарж гарах боломжтой.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        # Камерын ойролцоох матриц (жинхэнэ calibration хийвэл бүр сайн)
        fx = fy = w * 1.0
        cx = w / 2.0
        cy = h / 2.0
        camera_matrix = np.array(
            [[fx, 0, cx],
             [0, fy, cy],
             [0, 0, 1]], dtype=np.float32
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float32)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---- Маркер илрүүлэх (ArucoDetector) ----
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None and len(ids) > 0:
            # илэрсэн маркер зурна
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

            # pose estimate
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                corners, MARKER_LENGTH, camera_matrix, dist_coeffs
            )

            for rvec, tvec in zip(rvecs, tvecs):
                # coordinate axes (debug)
                cv2.drawFrameAxes(
                    frame, camera_matrix, dist_coeffs,
                    rvec, tvec, MARKER_LENGTH * 0.5
                )

                # моделийг жаахан дээш нь өргөх
                tvec_model = tvec.copy()
                tvec_model[0][1] -= MARKER_LENGTH * 0.2

                frame = draw_mesh_on_frame(
                    frame, mesh, rvec, tvec_model,
                    camera_matrix, dist_coeffs
                )

        cv2.imshow("AR 3D GLB (ArUco)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
