import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh


class HeadPose:

    def __init__(self):

        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def estimate(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None

        face = results.multi_face_landmarks[0]

        h, w = frame.shape[:2]

        # 2D image points
        image_points = np.array([

            (face.landmark[1].x*w, face.landmark[1].y*h),      # Nose

            (face.landmark[33].x*w, face.landmark[33].y*h),    # Left eye

            (face.landmark[263].x*w, face.landmark[263].y*h),  # Right eye

            (face.landmark[61].x*w, face.landmark[61].y*h),    # Left mouth

            (face.landmark[291].x*w, face.landmark[291].y*h),  # Right mouth

            (face.landmark[199].x*w, face.landmark[199].y*h)   # Chin

        ], dtype=np.float64)

        # 3D model points
        model_points = np.array([

            (0.0,0.0,0.0),

            (-30.0,-30.0,-30.0),

            (30.0,-30.0,-30.0),

            (-25.0,30.0,-30.0),

            (25.0,30.0,-30.0),

            (0.0,65.0,-5.0)

        ])

        focal = w

        camera_matrix = np.array([

            [focal,0,w/2],

            [0,focal,h/2],

            [0,0,1]

        ])

        dist = np.zeros((4,1))

        success, rvec, tvec = cv2.solvePnP(

            model_points,

            image_points,

            camera_matrix,

            dist,

            flags=cv2.SOLVEPNP_ITERATIVE

        )

        if not success:
            return None

        rot,_ = cv2.Rodrigues(rvec)

        proj = np.hstack((rot,tvec))

        _,_,_,_,_,_,euler = cv2.decomposeProjectionMatrix(proj)

        pitch = float(euler[0])
        yaw   = float(euler[1])
        roll  = float(euler[2])

        return pitch,yaw,roll
    def check(self, frame):

        pose = self.estimate(frame)

        if pose is None:

            return False,"NO FACE"

        pitch,yaw,roll = pose

        if abs(yaw) > 15:

            return True,"HEAD POSE OK"

        return False,"TURN YOUR HEAD LEFT OR RIGHT"
    def reset(self):
        self.previous_yaw = None
        self.move_count = 0