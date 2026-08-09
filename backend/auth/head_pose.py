import cv2
import mediapipe as mp
mp_face_mesh = mp.solutions.face_mesh


class HeadPose:

    def __init__(self):
        self.hold_count = 0
        self.miss_count = 0
        self.base_yaw = None
        self.base_pitch = None
        self.last_direction = None
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    
    def check(self, frame, direction):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if not results.multi_face_landmarks:
          self.hold_count = 0
          self.miss_count = 0
          self.base_yaw = None
          self.base_pitch = None
          self.last_direction = None
          return False, "NO FACE"
        face = results.multi_face_landmarks[0]
    # Key landmarks
        nose = face.landmark[1]

        left_eye = face.landmark[33]
        right_eye = face.landmark[263]

        forehead = face.landmark[10]
        chin = face.landmark[152]

    # -------------------------
    # LEFT / RIGHT
    # -------------------------

        eye_center_x = (left_eye.x + right_eye.x) / 2
        yaw_offset = nose.x - eye_center_x

    # -------------------------
    # UP / DOWN
    # -------------------------

        face_center_y = (forehead.y + chin.y) / 2
        pitch_offset = nose.y - face_center_y
       
        if self.last_direction != direction:
          self.base_yaw = None
          self.base_pitch = None
          self.hold_count = 0
          self.last_direction = direction
        if self.base_yaw is None:
          self.base_yaw = yaw_offset
          self.base_pitch = pitch_offset
        
        yaw_move = yaw_offset - self.base_yaw
        if abs(yaw_move) < 0.01:
            yaw_move = 0
        pitch_move = pitch_offset - self.base_pitch
       
        passed = False

        message = ""
        if direction == "HEAD_LEFT":
            passed = yaw_move < -0.06
            message = "⬅ TURN YOUR HEAD LEFT"

        elif direction == "HEAD_RIGHT":
           passed = yaw_move > 0.06
           message = "TURN YOUR HEAD RIGHT ➡"
        else:
          self.hold_count = 0
          self.miss_count = 0
          return False, "INVALID CHALLENGE"

        if passed:
           self.hold_count += 1
        else:
           self.hold_count = 0
        print("Hold :", self.hold_count)
        

        if self.hold_count >= 2:
         self.last_direction = None
         self.hold_count = 0
         self.miss_count = 0
         self.base_yaw = None
         self.base_pitch = None
         if direction == "HEAD_LEFT":
            return True, "LEFT OK"

         elif direction == "HEAD_RIGHT":
            return True, "RIGHT OK"

        return False, message
    def reset(self):
      self.hold_count = 0
      self.miss_count = 0
      self.base_yaw = None
      self.base_pitch = None
      self.last_direction = None
      