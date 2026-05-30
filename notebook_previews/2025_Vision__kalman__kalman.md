# 2025_Vision/kalman/kalman.ipynb

Source notebook: [`2025_Vision/kalman/kalman.ipynb`](../2025_Vision/kalman/kalman.ipynb)

# Kalman filter

more from here https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python

pip install filterpy

## Cell 2

```python
import numpy as np
import cv2
```

## Cell 3

```python
class KalmanFilter(object):
    def __init__(self, dt, u_x,u_y, std_acc, x_std_meas, y_std_meas):
        """
        :param dt: sampling time (time for 1 cycle)
        :param u_x: acceleration in x-direction
        :param u_y: acceleration in y-direction
        :param std_acc: process noise magnitude
        :param x_std_meas: standard deviation of the measurement in x-direction
        :param y_std_meas: standard deviation of the measurement in y-direction
        """
        # Define sampling time
        self.dt = dt
        # Define the  control input variables
        self.u = np.matrix([[u_x],[u_y]])
        # Intial State
        self.x = np.matrix([[0], [0], [0], [0]])
        # Define the State Transition Matrix A
        self.A = np.matrix([[1, 0, self.dt, 0],
                            [0, 1, 0, self.dt],
                            [0, 0, 1, 0],
                            [0, 0, 0, 1]])
        # Define the Control Input Matrix B
        self.B = np.matrix([[(self.dt**2)/2, 0],
                            [0, (self.dt**2)/2],
                            [self.dt,0],
                            [0,self.dt]])
        # Define Measurement Mapping Matrix
        self.H = np.matrix([[1, 0, 0, 0],
                            [0, 1, 0, 0]])
        #Initial Process Noise Covariance
        self.Q = np.matrix([[(self.dt**4)/4, 0, (self.dt**3)/2, 0],
                            [0, (self.dt**4)/4, 0, (self.dt**3)/2],
                            [(self.dt**3)/2, 0, self.dt**2, 0],
                            [0, (self.dt**3)/2, 0, self.dt**2]]) * std_acc**2
        #Initial Measurement Noise Covariance
        self.R = np.matrix([[x_std_meas**2,0],
                            [0, y_std_meas**2]])
        #Initial Covariance Matrix
        self.P = np.eye(self.A.shape[1])
    def predict(self):
        # Refer to :Eq.(9) and Eq.(10)  in https://machinelearningspace.com/object-tracking-simple-implementation-of-kalman-filter-in-python/?preview_id=1364&preview_nonce=52f6f1262e&preview=true&_thumbnail_id=1795
        # Update time state
        #x_k =Ax_(k-1) + Bu_(k-1)     Eq.(9)
        self.x = np.dot(self.A, self.x) + np.dot(self.B, self.u)
        # Calculate error covariance
        # P= A*P*A' + Q               Eq.(10)
        self.P = np.dot(np.dot(self.A, self.P), self.A.T) + self.Q
        return self.x[0:2]
    def update(self, z):
        # Refer to :Eq.(11), Eq.(12) and Eq.(13)  in https://machinelearningspace.com/object-tracking-simple-implementation-of-kalman-filter-in-python/?preview_id=1364&preview_nonce=52f6f1262e&preview=true&_thumbnail_id=1795
        # S = H*P*H'+R
        S = np.dot(self.H, np.dot(self.P, self.H.T)) + self.R
        # Calculate the Kalman Gain
        # K = P * H'* inv(H*P*H'+R)
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))  #Eq.(11)
        self.x = np.round(self.x + np.dot(K, (z - np.dot(self.H, self.x))))   #Eq.(12)
        I = np.eye(self.H.shape[1])
        # Update error covariance matrix
        self.P = (I - (K * self.H)) * self.P   #Eq.(13)
        return self.x[0:2]
```

## Cell 4

```python
def detect(frame,debugMode):
    # Convert frame from BGR to GRAY
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if (debugMode):
        cv2.imshow('gray', gray)
    # Edge detection using Canny function
    img_edges = cv2.Canny(gray,  50, 190, 3)
    if (debugMode):
        cv2.imshow('img_edges', img_edges)
    # Convert to black and white image
    ret, img_thresh = cv2.threshold(img_edges, 100, 255,cv2.THRESH_BINARY)
    if (debugMode):
        cv2.imshow('img_thresh', img_thresh)
    # Find contours
    contours, _ = cv2.findContours(img_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Set the accepted minimum & maximum radius of a detected object 
    centers=[]
    cv2.imshow('contours', img_thresh)
    detected_circles = cv2.HoughCircles(gray, 
                   cv2.HOUGH_GRADIENT, 1, 20, param1 = 50,
               param2 = 30, minRadius = 12, maxRadius = 40)
    if detected_circles is not None:
    # Convert the circle parameters a, b and r to integers.
        detected_circles = np.uint16(np.around(detected_circles))
  
        for pt in detected_circles[0, :]:
            a, b, r = pt[0], pt[1], pt[2]
            centers.append(np.array([[a], [b]]))
    return centers
```

## Cell 5

```python
def main():
    # Create opencv video capture object
    VideoCap = cv2.VideoCapture('tennis_ball.mp4')
    #Variable used to control the speed of reading the video
    ControlSpeedVar = 100  #Lowest: 1 - Highest:100
    HiSpeed = 10
    #Create KalmanFilter object KF
    #KalmanFilter(dt, u_x, u_y, std_acc, x_std_meas, y_std_meas)
    KF = KalmanFilter(0.1, 1, 1, 1, 0.1,0.1)
    debugMode=1
    while(True):
        # Read frame
        ret, frame = VideoCap.read()
        # Detect object
        centers = detect(frame,debugMode)
        # If centroids are detected then track them
        if (len(centers) > 0):
            # Draw the detected circle
            cv2.circle(frame, (int(centers[0][0]), int(centers[0][1])), 10, (0, 191, 255), 2)
            # Predict
            (x, y) = KF.predict()
            # Draw a rectangle as the predicted object position
            cv2.rectangle(frame, (int(x - 15), int(y - 15)), (int(x + 15), int(y + 15)), (255, 0, 0), 2)
            # Update
            (x1, y1) = KF.update(centers[0])
            # Draw a rectangle as the estimated object position
            cv2.rectangle(frame, (int(x1 - 15), int(y1 - 15)), (int(x1 + 15), int(y1 + 15)), (0, 0, 255), 2)
            cv2.putText(frame, "Estimated Position", (int(x1 + 15), int(y1 + 10)), 0, 0.5, (0, 0, 255), 2)
            cv2.putText(frame, "Predicted Position", (int(x + 15), int(y)), 0, 0.5, (255, 0, 0), 2)
            cv2.putText(frame, "Measured Position", (int(centers[0][0] + 15), int(centers[0][1] - 15)), 0, 0.5, (0,191,255), 2)
        cv2.imshow('image', frame)
        if cv2.waitKey(2) & 0xFF == ord('q'):
            VideoCap.release()
            cv2.destroyAllWindows()
            break
        cv2.waitKey(HiSpeed-ControlSpeedVar+1)
if __name__ == "__main__":
    # execute main
    main()
```

# Даалгавар 1

Ширээний теннис бөмбөгний илрүүлэлт сайжруулах

# Даалгавар 2

Ширээний теннис бөмбөгний estimated болон predicted цэгүүдийг оновчлох

# Даалгавар 3 Нэмэлт

Ширээний теннис бөмбөгний хурд болон чиглэл тодорхойлох

# Хугацаа 3 долоо хоног

## Cell 7

```python
import cv2
import numpy as np
import time


class KalmanFilter:
    def __init__(self, dt):
        self.dt = dt
        self.x = np.zeros((4,1), dtype=float)  

        self.A = np.array([[1,0,dt,0],
                           [0,1,0,dt],
                           [0,0,1,0],
                           [0,0,0,1]], dtype=float)

        self.H = np.array([[1,0,0,0],
                           [0,1,0,0]], dtype=float)

        self.Q = np.eye(4) * 0.001    
        self.R = np.eye(2) * 2.0       
        self.P = np.eye(4) * 500       

    def predict(self):
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x

    def update(self, z):
        z = np.asarray(z, dtype=float).reshape(2,1)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y = z - self.H @ self.x
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x
        

def detect_ball(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9,9), 0)
    edges = cv2.Canny(blur, 40, 150)
    _, thresh = cv2.threshold(edges, 80, 255, cv2.THRESH_BINARY)
    contours,_ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    balls = []
    for c in contours:
        area = cv2.contourArea(c)
        if area > 120:
            (x,y),r = cv2.minEnclosingCircle(c)
            if r > 6:
                balls.append((int(x),int(y),int(r)))
    return balls


def main():
    video_path = "tennis_ball.mp4"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Видео файл нээгдсэнгүй:", video_path)
        return

   
    BALL_DIAMETER_M = 0.04     
    SLOW_DELAY_MS = 120        
    KF = KalmanFilter(dt=0.1)

  
    pixel_to_meter = None
    prev_pos = None
    prev_time = None
    total_distance = 0.0
    speed_samples = []
    kalman_initialized = False

    print("▶ Автоматаар удаан гүйж байна. Q дарвал гарна.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("\n Видео дууслаа.")
            break

        balls = detect_ball(frame)

        if balls:
            cx, cy, r = balls[0]

            
            if not kalman_initialized:
                KF.x[0,0] = cx
                KF.x[1,0] = cy
                KF.x[2,0] = 0.0
                KF.x[3,0] = 0.0
                kalman_initialized = True

          
            if pixel_to_meter is None and r > 0:
                pixel_to_meter = BALL_DIAMETER_M / (2.0 * r)
                print("Scale set:", round(pixel_to_meter,6), "m/pixel")

           


           
            pred = KF.predict()
            px, py = int(pred[0,0]), int(pred[1,0])

  
            est = KF.update([cx, cy])
            ex, ey = int(est[0,0]), int(est[1,0])

           
           


            cv2.circle(frame, (cx,cy), r, (0,255,255), 2)             
            cv2.rectangle(frame, (px-10,py-10),(px+10,py+10),(255,0,0),2)
            cv2.rectangle(frame, (ex-10,ey-10),(ex+10,ey+10),(0,0,255),2)
            cv2.putText(frame,"Measured",(cx+10,cy-10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1)
            cv2.putText(frame,"Predicted",(px+10,py),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0),1)
            cv2.putText(frame,"Estimated",(ex+10,ey+10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1)

            
            if pixel_to_meter is not None:
                real_x = ex * pixel_to_meter
                real_y = ey * pixel_to_meter
                now = time.time()

                if prev_pos is not None:
                    dist = np.linalg.norm([real_x-prev_pos[0], real_y-prev_pos[1]])
                    total_distance += dist
                    dt = now - prev_time if prev_time is not None else 0
                    speed = dist / dt if dt > 0 else 0
                    speed_samples.append(speed)

                    cv2.putText(frame, f"Speed: {speed:.2f} m/s", (20,30),
                                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
                    cv2.putText(frame, f"Distance: {total_distance:.2f} m", (20,60),
                                cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,255),2)

                prev_pos = (real_x, real_y)
                prev_time = now
                


        cv2.imshow("Pingpong Auto (Slow)", frame)
        key = cv2.waitKey(SLOW_DELAY_MS) & 0xFF
        if key == ord('q'):
            print("\n⛔ Гарлаа (Q).")
            break

    cap.release()
    cv2.destroyAllWindows()

   
    if speed_samples:
        avg_speed = sum(speed_samples) / len(speed_samples)
        print("\n====================")
        print("Нийт зай:", round(total_distance,3), "м")
        print("Дундаж хурд:", round(avg_speed,3), "м/с")
        print("Frame тоо:", len(speed_samples))
        
        print("====================")
    else:
        print("\nХурд тооцоологдсонгүй (объект олдсонгүй байж магад).")




if __name__ == "__main__":
    main()
```

## Cell 8

```python
import cv2
import numpy as np
import time


class KalmanFilter:
    def __init__(self, dt):
        self.dt = dt
        self.x = np.zeros((4,1), dtype=float)  

        self.A = np.array([[1,0,dt,0],
                           [0,1,0,dt],
                           [0,0,1,0],
                           [0,0,0,1]], dtype=float)

        self.H = np.array([[1,0,0,0],
                           [0,1,0,0]], dtype=float)

        self.Q = np.eye(4) * 0.001    
        self.R = np.eye(2) * 2.0       
        self.P = np.eye(4) * 500       

    def predict(self):
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x

    def update(self, z):
        z = np.asarray(z, dtype=float).reshape(2,1)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y = z - self.H @ self.x
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x
        

def detect_ball(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9,9), 0)
    edges = cv2.Canny(blur, 40, 150)
    _, thresh = cv2.threshold(edges, 80, 255, cv2.THRESH_BINARY)
    contours,_ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    balls = []
    for c in contours:
        area = cv2.contourArea(c)
        if area > 120:
            (x,y),r = cv2.minEnclosingCircle(c)
            if r > 6:
                balls.append((int(x),int(y),int(r)))
    return balls


def main():
    video_path = "tennis_ball.mp4"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Видео файл нээгдсэнгүй:", video_path)
        return

    SLOW_DELAY_MS = 120        
    KF = KalmanFilter(dt=0.1)

    prev_pos = None        # өмнөх байрлал (pixel)
    prev_time = None       # өмнөх timestamp
    total_distance = 0.0   # нийт зай (pixel)
    speed_samples = []
    kalman_initialized = False

    print("▶ Автоматаар удаан гүйж байна. Q дарвал гарна.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("\n Видео дууслаа.")
            break

        balls = detect_ball(frame)

        if balls:
            cx, cy, r = balls[0]

            # Калман анхны инициализаци
            if not kalman_initialized:
                KF.x[0,0] = cx
                KF.x[1,0] = cy
                KF.x[2,0] = 0.0
                KF.x[3,0] = 0.0
                kalman_initialized = True
                prev_time = time.time()
                prev_pos = None

            # Калман predict / update
            pred = KF.predict()
            px, py = int(pred[0,0]), int(pred[1,0])

            est = KF.update([cx, cy])
            ex, ey = int(est[0,0]), int(est[1,0])

            # Visual
            cv2.circle(frame, (cx,cy), r, (0,255,255), 2)             
            cv2.rectangle(frame, (px-10,py-10),(px+10,py+10),(255,0,0),2)
            cv2.rectangle(frame, (ex-10,ey-10),(ex+10,ey+10),(0,0,255),2)
            cv2.putText(frame,"Measured",(cx+10,cy-10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1)
            cv2.putText(frame,"Predicted",(px+10,py),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0),1)
            cv2.putText(frame,"Estimated",(ex+10,ey+10),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1)

            # ⬇️ ОДОО ХЭСЭГ НЬ PIXEL-ЭЭР ЗАЙ, ХУРД ТООЦОЖ БАЙНА
            now = time.time()

            if prev_pos is not None and prev_time is not None:
                # хоёр цэгийн Евклид зай (pixel)
                dist = np.linalg.norm([ex - prev_pos[0], ey - prev_pos[1]])
                total_distance += dist
                dt = now - prev_time if prev_time is not None else 0
                speed = dist / dt if dt > 0 else 0   # pixel / second
                speed_samples.append(speed)

                cv2.putText(frame, f"Speed: {speed:.2f} px/s", (20,30),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
                cv2.putText(frame, f"Distance: {total_distance:.2f} px", (20,60),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,255),2)

            prev_pos = (ex, ey)
            prev_time = now

        cv2.imshow("Pingpong Auto (Slow)", frame)
        key = cv2.waitKey(SLOW_DELAY_MS) & 0xFF
        if key == ord('q'):
            print("\n⛔ Гарлаа (Q).")
            break

    cap.release()
    cv2.destroyAllWindows()

    if speed_samples:
        avg_speed = sum(speed_samples) / len(speed_samples)
        print("\n====================")
        print("Нийт зай:", round(total_distance,3), "pixel")
        print("Дундаж хурд:", round(avg_speed,3), "pixel/second")
        print("Frame тоо:", len(speed_samples))
        print("====================")
    else:
        print("\nХурд тооцоологдсонгүй (объект олдсонгүй байж магад).")


if __name__ == "__main__":
    main()
```

## Cell 9

```python
import cv2
import numpy as np


class KalmanFilter:
    def __init__(self, dt):
        self.dt = dt
        # [x, y, vx, vy]^T
        self.x = np.zeros((4, 1), dtype=float)

        # State transition matrix
        self.A = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1]
        ], dtype=float)

        # Measurement matrix (зөвхөн x,y-г хэмжинэ)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)

        # Process noise (хөдөлгөөний тодорхойгүй)
        # Хэрэв prediction их хоцорвол Q-г нэмээд үзэж болно
        self.Q = np.eye(4, dtype=float) * 0.01

        # Measurement noise (камерын шуугиан)
        # Хэрэв хэмжилт их савлаад байвал R-г өсгө
        self.R = np.eye(2, dtype=float) * 4.0

        # Эхний коварианс (итгэлгүй байдал)
        self.P = np.eye(4, dtype=float) * 500.0

    def predict(self):
        # Төлөв таамаглах
        self.x = self.A @ self.x
        # Коварианс шинэчлэх
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x

    def update(self, z):
        # z = [measured_x, measured_y]
        z = np.asarray(z, dtype=float).reshape(2, 1)

        # Калманын стандарт формулууд
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y = z - self.H @ self.x          # innovation

        # Зассан төлөв
        self.x = self.x + K @ y
        # Зассан коварианс
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x


def detect_ball(frame):
    """Контур ашиглаад бөмбөгийг (дугуй объект) илрүүлнэ."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    edges = cv2.Canny(blur, 40, 150)
    _, thresh = cv2.threshold(edges, 80, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    balls = []
    for c in contours:
        area = cv2.contourArea(c)
        if area > 120:  # жижиг шумуудыг хасах
            (x, y), r = cv2.minEnclosingCircle(c)
            if r > 6:   # маш жижиг дугуйчуудаас салах
                balls.append((int(x), int(y), int(r)))
    return balls


def main():
    video_path = "tennis_ball.mp4"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Видео файл нээгдсэнгүй:", video_path)
        return

    # Видеоны FPS аваад dt тооцно
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0  # нөөц хувилбар
    dt = 1.0 / fps
    print(f"[INFO] FPS: {fps:.2f}, dt: {dt:.4f} sec/frame")

    SLOW_DELAY_MS = 120  # UI дээр удаан тоглуулах (энэ fps-ээс хамаарахгүй)
    KF = KalmanFilter(dt=dt)


    prev_pos = None
    total_distance = 0.0
    speed_samples = []
    kalman_initialized = False

    track_points = []      # траектори
    max_track_len = 200

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        balls = detect_ball(frame)

        if balls:
            if len(balls) > 1:
                balls.sort(key=lambda b: b[2], reverse=True)
            cx, cy, r = balls[0]

            if not kalman_initialized:
                KF.x[0,0] = cx
                KF.x[1,0] = cy
                KF.x[2,0] = 0.0
                KF.x[3,0] = 0.0
                kalman_initialized = True
                prev_pos = None

            pred = KF.predict()
            px, py = int(pred[0,0]), int(pred[1,0])

            est = KF.update([cx, cy])
            ex, ey = int(est[0,0]), int(est[1,0])

            # --- track history ---
            track_points.append((ex, ey))
            if len(track_points) > max_track_len:
                track_points.pop(0)

            # (Measured / Predicted / Estimated-ээ зурна)
            ...

            # (speed/distance-ээ тооцно)
            ...

        else:
            # Бөмбөг харагдахгүй үед зөвхөн predict
            if kalman_initialized:
                pred = KF.predict()
                px, py = int(pred[0,0]), int(pred[1,0])
                ex, ey = px, py
                track_points.append((ex, ey))
                if len(track_points) > max_track_len:
                    track_points.pop(0)
                cv2.rectangle(frame,
                              (px-10,py-10),(px+10,py+10),
                              (255,0,0),2)

        # --- траектори зурах ---
        if len(track_points) > 1:
            for i in range(1, len(track_points)):
                cv2.line(frame, track_points[i-1], track_points[i],
                         (0,0,255), 2)

        cv2.imshow("Pingpong Auto (Slow)", frame)
        key = cv2.waitKey(SLOW_DELAY_MS) & 0xFF
        if key == ord('q'):
            print("\n⛔ Гарлаа (Q).")
            break

    cap.release()
    cv2.destroyAllWindows()

    # ---- Төгсгөлийн статистик ----
    if speed_samples:
        avg_speed = sum(speed_samples) / len(speed_samples)
        print("\n====================")
        print("Нийт зай:", round(total_distance, 3), "pixel")
        print("Дундаж хурд:", round(avg_speed, 3), "pixel/second")
        print("Frame тоо:", len(speed_samples))
        print("====================")
    else:
        print("\nХурд тооцоологдсонгүй (объект олдсонгүй байж магад).")


if __name__ == "__main__":
    main()
```

