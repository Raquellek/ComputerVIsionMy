import cv2
import numpy as np
import trimesh
import pyrender

# -------------------------
# 1) GLB МОДЕЛЬ РЭНДЭРЛЭХ
# -------------------------
def render_glb_to_image(glb_path, img_size=(512, 512)):
    # GLB модель унших
    mesh = trimesh.load(glb_path)

    # Pyrender scene руу оруулах
    scene = pyrender.Scene()
    mesh_node = pyrender.Mesh.from_trimesh(mesh, smooth=True)
    scene.add(mesh_node)

    # Гэрэл нэмэх
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
    scene.add(light, pose=np.eye(4))

    # Камер тохируулах (жижиг demo кам)
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
    cam_pose = np.eye(4)
    cam_pose[2, 3] = 2.5  # моделээс холдуулах
    scene.add(camera, pose=cam_pose)

    # Offscreen renderer
    r = pyrender.OffscreenRenderer(viewport_width=img_size[0],
                                   viewport_height=img_size[1])
    color, depth = r.render(scene)
    r.delete()

    # RGBA болгохын тулд маск хийе (хар дэвсгэрийг alpha 0 болгох)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    _, alpha = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    rgba = cv2.cvtColor(color, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha

    return rgba


# -------------------------
# 2) ЗУРГИЙГ ХОМОГРАФИГААР ОЛДОХОД OVERLAY ХИЙХ
# -------------------------
def overlay_model_on_frame(frame, model_rgba, homography, ref_shape):
    h_ref, w_ref = ref_shape

    # Reference image-ийн булангууд
    pts_ref = np.float32([[0, 0],
                          [w_ref, 0],
                          [w_ref, h_ref],
                          [0, h_ref]]).reshape(-1, 1, 2)
    pts_dst = cv2.perspectiveTransform(pts_ref, homography)

    # Моделийн зурагтай адил хэмжээний маск
    h_m, w_m, _ = model_rgba.shape

    # Моделийг reference-тэй ижил хэмжээтэй болгох
    model_resized = cv2.resize(model_rgba, (w_ref, h_ref))

    # Модель дээрээс 4 цэг авна (reference-тай адил)
    src = np.float32([[0, 0],
                      [w_ref, 0],
                      [w_ref, h_ref],
                      [0, h_ref]]).reshape(-1, 1, 2)
    dst = pts_dst

    # Моделийн зургийг фрэйм рүү warp хийх homography
    H_model, _ = cv2.findHomography(src, dst)

    if H_model is None:
        return frame

    # Моделийн зургийг frame-ийн хэмжээтэй warp хийх
    warped_model = cv2.warpPerspective(
        model_resized,
        H_model,
        (frame.shape[1], frame.shape[0]),
        borderMode=cv2.BORDER_TRANSPARENT
    )

    # Alpha channel-аас маск авах
    alpha = warped_model[:, :, 3] / 255.0
    alpha = alpha[..., np.newaxis]

    # Frame + warped model-ийг alpha blending
    frame_rgb = frame.astype(np.float32)
    model_rgb = warped_model[:, :, :3].astype(np.float32)

    blended = frame_rgb * (1 - alpha) + model_rgb * alpha
    blended = blended.astype(np.uint8)

    return blended


# -------------------------
# 3) КАМЕРААР REFERENCE ЗУРГИЙГ ТАНИЖ, МОДЕЛЬ ОВЕРЛЭЙ ХИЙХ
# -------------------------
def main():
    # GLB моделийг нэг удаа рэндэрлээд RGBA зураг болгоно
    model_rgba = render_glb_to_image("model.glb", img_size=(512, 512))

    # Reference зураг унших (таних зураг)
    ref_img = cv2.imread("reference.jpg", cv2.IMREAD_GRAYSCALE)
    if ref_img is None:
        print("reference.jpg олдсонгүй!")
        return

    h_ref, w_ref = ref_img.shape

    # ORB feature detector
    orb = cv2.ORB_create(nfeatures=1000)
    kp_ref, des_ref = orb.detectAndCompute(ref_img, None)

    # Matcher
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    # Камераас видео
    cap = cv2.VideoCapture(0)  # 0 = default webcam
    if not cap.isOpened():
        print("Камер нээгдсэнгүй!")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Feature олж matching хийх
        kp_frame, des_frame = orb.detectAndCompute(frame_gray, None)
        if des_frame is None or des_ref is None:
            cv2.imshow("AR Demo", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC дарвал гарах
                break
            continue

        matches = bf.knnMatch(des_ref, des_frame, k=2)

        # Lowe's ratio test
        good_matches = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        # Хэрэв хангалттай тохирсон байвал homography олно
        if len(good_matches) > 10:
            src_pts = np.float32(
                [kp_ref[m.queryIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)
            dst_pts = np.float32(
                [kp_frame[m.trainIdx].pt for m in good_matches]
            ).reshape(-1, 1, 2)

            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

            if H is not None:
                # Моделийн зургийг энэ homography дээр оверлей хийх
                frame = overlay_model_on_frame(frame, model_rgba, H, (h_ref, w_ref))

                # Reference-ийн хүрээ зурж өгье (харуулах зорилгоор)
                pts = np.float32([[0, 0],
                                  [w_ref, 0],
                                  [w_ref, h_ref],
                                  [0, h_ref]]).reshape(-1, 1, 2)
                dst = cv2.perspectiveTransform(pts, H)
                frame = cv2.polylines(frame, [np.int32(dst)], True, (0, 255, 0), 3)
        else:
            # Reference олдоогүй үед frame-ээ шууд харуулна
            pass

        cv2.imshow("AR Demo", frame)

        key = cv2.waitKey(1)
        if key == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
