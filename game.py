import pygame
import random
import time
import cv2
import mediapipe as mp
import threading
from pygame.locals import *

# ================= VARIABLES =================
SCREEN_WIDHT = 400
SCREEN_HEIGHT = 600
SPEED = 20
GRAVITY = 2.5
GAME_SPEED = 15

GROUND_WIDHT = 2 * SCREEN_WIDHT
GROUND_HEIGHT= 100

PIPE_WIDHT = 80
PIPE_HEIGHT = 500
PIPE_GAP = 150

wing = 'assets/audio/wing.wav'
hit = 'assets/audio/hit.wav'

pygame.mixer.init()

# ================= MEDIAPIPE SETUP =================
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

face_options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)
face_landmarker = FaceLandmarker.create_from_options(face_options)

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)
hand_landmarker = HandLandmarker.create_from_options(hand_options)

# EAR indices cho MediaPipe Face Mesh (478 điểm)
# Mắt trái (nhìn từ camera lật lại)
LEFT_EYE = [33, 160, 158, 133, 153, 144] 
# Mắt phải 
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def calculate_ear(landmarks, eye_indices, w, h):
    import math
    
    # helper: euclidian distance
    def dist(p1, p2):
        return math.hypot((p1.x - p2.x)*w, (p1.y - p2.y)*h)
    
    p1 = landmarks[eye_indices[0]]
    p2 = landmarks[eye_indices[1]]
    p3 = landmarks[eye_indices[2]]
    p4 = landmarks[eye_indices[3]]
    p5 = landmarks[eye_indices[4]]
    p6 = landmarks[eye_indices[5]]
    
    # Dọc = p2->p6 + p3->p5
    v1 = dist(p2, p6)
    v2 = dist(p3, p5)
    
    # Ngang = p1->p4
    h1 = dist(p1, p4)
    if h1 == 0:
        return 0.0
    
    return (v1 + v2) / (2.0 * h1)
cap = cv2.VideoCapture(0)


# ================= CLASSES =================
class Bird(pygame.sprite.Sprite):
    def __init__(self):
        pygame.sprite.Sprite.__init__(self)
        self.images =  [pygame.image.load('assets/sprites/bluebird-upflap.png').convert_alpha(),
                        pygame.image.load('assets/sprites/bluebird-midflap.png').convert_alpha(),
                        pygame.image.load('assets/sprites/bluebird-downflap.png').convert_alpha()]
        self.speed = SPEED
        self.current_image = 0
        self.image = pygame.image.load('assets/sprites/bluebird-upflap.png').convert_alpha()
        self.mask = pygame.mask.from_surface(self.image)
        self.rect = self.image.get_rect()
        self.rect[0] = SCREEN_WIDHT / 6
        self.rect[1] = SCREEN_HEIGHT / 2

    def update(self):
        self.current_image = (self.current_image + 1) % 3
        self.image = self.images[self.current_image]
        self.speed += GRAVITY
        
        #UPDATE HEIGHT
        self.rect[1] += self.speed

    def bump(self):
        self.speed = -SPEED

    def begin(self):
        self.current_image = (self.current_image + 1) % 3
        self.image = self.images[self.current_image]


class Pipe(pygame.sprite.Sprite):
    def __init__(self, inverted, xpos, ysize):
        pygame.sprite.Sprite.__init__(self)
        self.image = pygame.image.load('assets/sprites/pipe-green.png').convert_alpha()
        self.image = pygame.transform.scale(self.image, (PIPE_WIDHT, PIPE_HEIGHT))
        self.rect = self.image.get_rect()
        self.rect[0] = xpos

        if inverted:
            self.image = pygame.transform.flip(self.image, False, True)
            self.rect[1] = - (self.rect[3] - ysize)
        else:
            self.rect[1] = SCREEN_HEIGHT - ysize

        self.mask = pygame.mask.from_surface(self.image)

    def update(self, *args):
        self.rect[0] -= GAME_SPEED

class Ground(pygame.sprite.Sprite):
    def __init__(self, xpos):
        pygame.sprite.Sprite.__init__(self)
        self.image = pygame.image.load('assets/sprites/base.png').convert_alpha()
        self.image = pygame.transform.scale(self.image, (GROUND_WIDHT, GROUND_HEIGHT))
        self.mask = pygame.mask.from_surface(self.image)
        self.rect = self.image.get_rect()
        self.rect[0] = xpos
        self.rect[1] = SCREEN_HEIGHT - GROUND_HEIGHT

    def update(self, *args):
        self.rect[0] -= GAME_SPEED


# ================= UTILITIES =================
def is_off_screen(sprite):
    return sprite.rect[0] < -(sprite.rect[2])

def get_random_pipes(xpos):
    size = random.randint(100, 300)
    pipe = Pipe(False, xpos, size)
    pipe_inverted = Pipe(True, xpos, SCREEN_HEIGHT - size - PIPE_GAP)
    return pipe, pipe_inverted


# ================= MAIN GAME LOOP =================
pygame.init()
screen = pygame.display.set_mode((SCREEN_WIDHT, SCREEN_HEIGHT))
pygame.display.set_caption('Flappy Bird - Hand Control')

BACKGROUND = pygame.image.load('assets/sprites/background-day.png')
BACKGROUND = pygame.transform.scale(BACKGROUND, (SCREEN_WIDHT, SCREEN_HEIGHT))
BEGIN_IMAGE = pygame.image.load('assets/sprites/message.png').convert_alpha()

def reset_game():
    bird_group = pygame.sprite.Group()
    bird = Bird()
    bird_group.add(bird)

    ground_group = pygame.sprite.Group()
    for i in range (2):
        ground = Ground(GROUND_WIDHT * i)
        ground_group.add(ground)

    pipe_group = pygame.sprite.Group()
    for i in range (2):
        pipes = get_random_pipes(SCREEN_WIDHT * i + 800)
        pipe_group.add(pipes[0])
        pipe_group.add(pipes[1])

    return bird_group, bird, ground_group, pipe_group

bird_group, bird, ground_group, pipe_group = reset_game()

clock = pygame.time.Clock()

# ================= BACKGROUND THREAD FOR WEBCAM =================
latest_action = False
latest_cam_surf = None
running = True

import math

def calculate_distance(lm1, lm2):
    return math.hypot(lm1.x - lm2.x, lm1.y - lm2.y)

def camera_thread_func():
    global latest_action, latest_cam_surf, running
    
    cap = cv2.VideoCapture(0)
    blink_timer = 0
    EAR_THRESHOLD = 0.20 # Ngưỡng nhắm mắt (tùy chỉnh nếu cần thiết)
    
    while running and cap.isOpened():
        ret, frame = cap.read()
        if not ret: continue
        
        # Lật ngang và chuyển đổi màu
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp = int(time.time() * 1000)
        
        try:
            face_result = face_landmarker.detect_for_video(mp_image, timestamp)
            hand_result = hand_landmarker.detect_for_video(mp_image, timestamp)
        except Exception:
            continue
            
        h, w, _ = frame.shape
        action_detected = False

        if face_result.face_landmarks:
            for face_landmarks in face_result.face_landmarks:
                # Tính toán EAR
                left_ear = calculate_ear(face_landmarks, LEFT_EYE, w, h)
                right_ear = calculate_ear(face_landmarks, RIGHT_EYE, w, h)
                avg_ear = (left_ear + right_ear) / 2.0
                
                # Cập nhật thuật toán chống nháy đúp (debounce)
                if avg_ear < EAR_THRESHOLD:
                    if time.time() - blink_timer > 0.3: # Chỉ ghi nhận nháy mắt mỗi 0.3s
                        action_detected = True
                        blink_timer = time.time()
                        
                # Vẽ debug cho viền mắt
                for lm_idx in LEFT_EYE + RIGHT_EYE:
                    lm = face_landmarks[lm_idx]
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(rgb_frame, (cx, cy), 1, (0, 255, 0), cv2.FILLED)

        if hand_result.hand_landmarks:
            for hand_landmarks in hand_result.hand_landmarks:
                lm_thumb = hand_landmarks[4]
                lm_index = hand_landmarks[8]
                
                # Tính khoảng cách giữa ngón cái và ngón trỏ (tỷ lệ 0-1)
                dist = calculate_distance(lm_thumb, lm_index)
                
                if dist < 0.05: # Ngưỡng chụm tay
                    if time.time() - blink_timer > 0.3:
                        action_detected = True
                        blink_timer = time.time()
                
                # Vẽ debug cho ngón tay
                cx1, cy1 = int(lm_thumb.x * w), int(lm_thumb.y * h)
                cx2, cy2 = int(lm_index.x * w), int(lm_index.y * h)
                cv2.circle(rgb_frame, (cx1, cy1), 5, (255, 0, 0), cv2.FILLED)
                cv2.circle(rgb_frame, (cx2, cy2), 5, (255, 0, 0), cv2.FILLED)
                cv2.line(rgb_frame, (cx1, cy1), (cx2, cy2), (255, 0, 0), 2)

        # Cập nhật global state
        if action_detected:
            latest_action = True
        
        # Convert frame to Pygame surface safely
        small_frame = cv2.resize(rgb_frame, (100, 75))
        small_frame = cv2.rotate(small_frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
        latest_cam_surf = small_frame

    cap.release()

# Start camera thread
cam_thread = threading.Thread(target=camera_thread_func)
cam_thread.daemon = True
cam_thread.start()

# --- MÀN HÌNH BẮT ĐẦU ---
begin = True
while begin and running:
    clock.tick(15)
    
    for event in pygame.event.get():
        if event.type == QUIT:
            running = False
            begin = False
        if event.type == KEYDOWN:
            if event.key == K_SPACE or event.key == K_UP:
                pygame.mixer.music.load(wing)
                pygame.mixer.music.play()
                begin = False

    screen.blit(BACKGROUND, (0, 0))
    screen.blit(BEGIN_IMAGE, (120, 150))

    if is_off_screen(ground_group.sprites()[0]):
        ground_group.remove(ground_group.sprites()[0])
        new_ground = Ground(GROUND_WIDHT - 20)
        ground_group.add(new_ground)

    # Cử chỉ lúc khởi động trò chơi
    if latest_action:
        latest_action = False
        bird.bump()
        pygame.mixer.music.load(wing)
        pygame.mixer.music.play()
        begin = False

    bird.begin()
    ground_group.update()
    bird_group.draw(screen)
    ground_group.draw(screen)
    
    # Hiển thị camera góc màn hình
    if latest_cam_surf is not None:
        surf = pygame.surfarray.make_surface(latest_cam_surf)
        surf = pygame.transform.flip(surf, True, False)
        screen.blit(surf, (SCREEN_WIDHT - 110, 10))
    
    pygame.display.update()


# --- VÒNG LẶP CHƠI CHÍNH ---
game_over = False
while running:
    clock.tick(15)

    for event in pygame.event.get():
        if event.type == QUIT:
            running = False
        if event.type == KEYDOWN:
            if event.key == K_SPACE or event.key == K_UP:
                if game_over:
                    # Chơi lại
                    bird_group, bird, ground_group, pipe_group = reset_game()
                    game_over = False
                else:
                    bird.bump()
                    pygame.mixer.music.load(wing)
                    pygame.mixer.music.play()
    
    if not game_over and latest_action:
        latest_action = False
        bird.bump()
        pygame.mixer.music.load(wing)
        pygame.mixer.music.play()
        
    screen.blit(BACKGROUND, (0, 0))

    if not game_over:
        if is_off_screen(ground_group.sprites()[0]):
            ground_group.remove(ground_group.sprites()[0])
            new_ground = Ground(GROUND_WIDHT - 20)
            ground_group.add(new_ground)

        if is_off_screen(pipe_group.sprites()[0]):
            pipe_group.remove(pipe_group.sprites()[0])
            pipe_group.remove(pipe_group.sprites()[0])
            pipes = get_random_pipes(SCREEN_WIDHT * 2)
            pipe_group.add(pipes[0])
            pipe_group.add(pipes[1])

        # Cập nhật vị trí chim dựa trên trọng lực
        bird_group.sprites()[0].update()
        ground_group.update()
        pipe_group.update()

        # Kiểm tra va chạm (Đầu ống và mặt đất)
        # Vì ngón tay có thể điều khiển xuyên tường nếu không giới hạn màn hình
        if (pygame.sprite.groupcollide(bird_group, ground_group, False, False, pygame.sprite.collide_mask) or
                pygame.sprite.groupcollide(bird_group, pipe_group, False, False, pygame.sprite.collide_mask)):
            pygame.mixer.music.load(hit)
            pygame.mixer.music.play()
            game_over = True
            
        # Giới hạn trần nhà
        if bird.rect[1] < 0:
            bird.rect[1] = 0

    bird_group.draw(screen)
    pipe_group.draw(screen)
    ground_group.draw(screen)

    # Vẽ game over
    if game_over:
        msg = pygame.font.SysFont("Arial", 30).render("Game Over - Nháy mắt hoặc Chụm tay để thử lại", True, (255, 0, 0))
        screen.blit(msg, (20, SCREEN_HEIGHT // 2))
        # Nếu bị game over, có thể reset bằng cách nháy mắt hoặc chụm tay
        if latest_action:
            latest_action = False
            bird_group, bird, ground_group, pipe_group = reset_game()
            game_over = False
            pygame.mixer.music.load(wing)
            pygame.mixer.music.play()

    # Hiển thị camera góc màn hình
    if latest_cam_surf is not None:
        surf = pygame.surfarray.make_surface(latest_cam_surf)
        surf = pygame.transform.flip(surf, True, False)
        screen.blit(surf, (SCREEN_WIDHT - 110, 10))

    pygame.display.update()

running = False
cam_thread.join(timeout=1.0)
cv2.destroyAllWindows()
pygame.quit()
