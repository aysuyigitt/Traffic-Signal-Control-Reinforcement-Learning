# =============================================================================
# traffic_env_base.py — Pygame trafik simülasyonu motoru
# =============================================================================

import time
import random
import threading
import pygame
import sys
import os
import torch
from PIL import Image
from torchvision import transforms

from ambulance_detector import AmbulanceCNN

_ambulance_cache         = [0, 0, 0, 0]
_ambulance_cache_counter = 0
AMBULANCE_CACHE_INTERVAL = 30  # her 30 frame'de bir CNN çalışır

# =========================================================
# CNN Model Yükleme
# =========================================================

cnn_model = AmbulanceCNN()

cnn_model.load_state_dict(
    torch.load("ambulance_cnn_model.pth")
)

cnn_model.eval()

cnn_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

def predict_vehicle_image(vehicle):
    """
    Kamera bölgesine giren aracın görüntüsünü CNN modeline verir.
    Çıktı: 'ambulance' veya 'normal'
    """

    image_surface = vehicle.currentImage

    image_string = pygame.image.tostring(image_surface, "RGB")

    image = Image.frombytes(
        "RGB",
        image_surface.get_size(),
        image_string
    )

    image = cnn_transform(image)
    image = image.unsqueeze(0)

    with torch.no_grad():
        outputs = cnn_model(image)
        _, predicted = torch.max(outputs, 1)

    classes = ["ambulance", "normal"]
    return classes[predicted.item()]

BASE_PATH = os.path.dirname(os.path.abspath(__file__))

defaultGreen = {0: 10, 1: 10, 2: 10, 3: 10}
defaultRed = 150
defaultYellow = 5

signals = []
noOfSignals = 4

currentGreen = 0
nextGreen = 1
currentYellow = 0

speeds = {
    'car': 4.5,
    'bus': 3.5,
    'truck': 3.2,
    'bike': 5.0,
    'ambulance': 6.0
}

spawn_x = {
    'right': [0, 0, 0],
    'down': [755, 727, 697],
    'left': [1400, 1400, 1400],
    'up': [602, 627, 657]
}

spawn_y = {
    'right': [348, 370, 398],
    'down': [0, 0, 0],
    'left': [498, 466, 436],
    'up': [800, 800, 800]
}

vehicles = {
    'right': {0: [], 1: [], 2: [], 'crossed': 0},
    'down': {0: [], 1: [], 2: [], 'crossed': 0},
    'left': {0: [], 1: [], 2: [], 'crossed': 0},
    'up': {0: [], 1: [], 2: [], 'crossed': 0}
}

vehicleTypes = {0: 'car', 1: 'bus', 2: 'truck', 3: 'bike', 4: 'ambulance'}
directionNumbers = {0: 'right', 1: 'down', 2: 'left', 3: 'up'}

signalCoods = [(530, 230), (810, 230), (810, 570), (530, 570)]
signalTimerCoods = [(530, 210), (810, 210), (810, 550), (530, 550)]

stopLines = {
    'right': 590,
    'down': 330,
    'left': 800,
    'up': 535
}

camera_zones = {
    'right': pygame.Rect(420, 330, 170, 100),
    'down':  pygame.Rect(670, 170, 120, 160),
    'left':  pygame.Rect(800, 420, 180, 100),
    'up':    pygame.Rect(590, 535, 120, 160)
}

defaultStop = {
    'right': 580,
    'down': 320,
    'left': 810,
    'up': 545
}

# Dönüş başlangıç noktaları
mid = {
    'right': {'x': 705, 'y': 445},
    'down': {'x': 695, 'y': 450},
    'left': {'x': 695, 'y': 425},
    'up': {'x': 695, 'y': 400}
}

rotationAngle = 3

stoppingGap = 15
movingGap = 15

pygame.init()
simulation = pygame.sprite.Group()


class TrafficSignal:
    def __init__(self, red, yellow, green):
        self.red = red
        self.yellow = yellow
        self.green = green
        self.signalText = ""


class Vehicle(pygame.sprite.Sprite):

    def __init__(self, lane, vehicleClass, direction_number, direction):
        pygame.sprite.Sprite.__init__(self)

        self.lane = lane
        self.vehicleClass = vehicleClass
        self.speed = speeds[vehicleClass]
        self.direction_number = direction_number
        self.direction = direction
        self.crossed = 0

        # Sadece sağ şeritteki araçların bir kısmı dönecek
        # lane 2 = sağ şerit
        self.willTurn = 1 if lane == 2 and random.random() < 0.65 else 0
        self.turned = 0
        self.rotateAngle = 0

        self.x = spawn_x[direction][lane]
        self.y = spawn_y[direction][lane]

        path = os.path.join(BASE_PATH, "images", direction, vehicleClass + ".png")
        self.originalImage = pygame.image.load(path).convert_alpha()

# Arabalara rastgele renk tonu ver
        color_options = [
           (220, 220, 220),  # normal
           (180, 60, 60),    # kırmızımsı
           (60, 90, 180),   # mavimsi
           (60, 140, 80),   # yeşilimsi
           (200, 180, 60),   # sarımsı
           (120, 120, 120),  # gri
        ]

        if vehicleClass == 'ambulance':
           tint = (255, 255, 255)
        else:
          tint = random.choice(color_options)

        colored_image = self.originalImage.copy()
        colored_image.fill(
            tint + (255,),
            special_flags=pygame.BLEND_RGBA_MULT
        )


        self.originalImage = colored_image
        self.currentImage = self.originalImage.copy()
        self.image = self.currentImage

        width = self.currentImage.get_rect().width
        height = self.currentImage.get_rect().height

        lane_list = vehicles[direction][lane]

        if len(lane_list) > 0:
            prev = lane_list[-1]

            if direction == 'right':
                self.x = min(self.x, prev.x - width - stoppingGap)

            elif direction == 'left':
                self.x = max(self.x, prev.x + prev.currentImage.get_rect().width + stoppingGap)

            elif direction == 'down':
                self.y = min(self.y, prev.y - height - stoppingGap)

            elif direction == 'up':
                self.y = max(self.y, prev.y + prev.currentImage.get_rect().height + stoppingGap)

        if len(lane_list) > 0 and lane_list[-1].crossed == 0:
            prev = lane_list[-1]

            if direction == 'right':
                self.stop = prev.stop - prev.currentImage.get_rect().width - stoppingGap

            elif direction == 'left':
                self.stop = prev.stop + prev.currentImage.get_rect().width + stoppingGap

            elif direction == 'down':
                self.stop = prev.stop - prev.currentImage.get_rect().height - stoppingGap

            elif direction == 'up':
                self.stop = prev.stop + prev.currentImage.get_rect().height + stoppingGap

        else:
            self.stop = defaultStop[direction]

        vehicles[direction][lane].append(self)
        self.index = len(vehicles[direction][lane]) - 1

        simulation.add(self)

    def render(self, screen):
        screen.blit(self.currentImage, (self.x, self.y))

    def move(self):
        d = self.direction
        lane = self.lane

        width = self.currentImage.get_rect().width
        height = self.currentImage.get_rect().height

        if d == 'right':
            if self.crossed == 0 and self.x + width > stopLines[d]:
                self.crossed = 1
                vehicles[d]['crossed'] += 1

            if self.willTurn == 1:
                if self.crossed == 0 or self.x + width < mid[d]['x']:
                    gap_ok = (
                        self.index == 0 or
                        self.x + width < vehicles[d][lane][self.index - 1].x - movingGap or
                        vehicles[d][lane][self.index - 1].turned == 1
                    )

                    can_go = self.crossed == 1 or (currentGreen == 0 and currentYellow == 0)

                    if (self.x + width <= self.stop or can_go) and gap_ok:
                        self.x += self.speed

                else:
                    if self.turned == 0:
                        self.rotateAngle += rotationAngle
                        if self.rotateAngle > 90:
                            self.rotateAngle = 90

                        self.currentImage = pygame.transform.rotate(
                            self.originalImage,
                            -self.rotateAngle
                        )
                        self.image = self.currentImage

                        self.x += 2
                        self.y += 1.8

                        if self.rotateAngle >= 90:
                            self.turned = 1

                    else:
                        gap_ok = (
                            self.index == 0 or
                            self.y + height < vehicles[d][lane][self.index - 1].y - movingGap or
                            self.x + width < vehicles[d][lane][self.index - 1].x - movingGap
                        )

                        if gap_ok:
                            self.y += self.speed

            else:
                gap_ok = (
                    self.index == 0 or
                    self.x + width < vehicles[d][lane][self.index - 1].x - movingGap or
                    vehicles[d][lane][self.index - 1].turned == 1
                )

                can_go = self.crossed == 1 or (currentGreen == 0 and currentYellow == 0)

                if (self.x + width <= self.stop or can_go) and gap_ok:
                    self.x += self.speed

        elif d == 'down':
            if self.crossed == 0 and self.y + height > stopLines[d]:
                self.crossed = 1
                vehicles[d]['crossed'] += 1

            if self.willTurn == 1:
                if self.crossed == 0 or self.y + height < mid[d]['y']:
                    gap_ok = (
                        self.index == 0 or
                        self.y + height < vehicles[d][lane][self.index - 1].y - movingGap or
                        vehicles[d][lane][self.index - 1].turned == 1
                    )

                    can_go = self.crossed == 1 or (currentGreen == 1 and currentYellow == 0)

                    if (self.y + height <= self.stop or can_go) and gap_ok:
                        self.y += self.speed

                else:
                    if self.turned == 0:
                        self.rotateAngle += rotationAngle
                        if self.rotateAngle > 90:
                            self.rotateAngle = 90

                        self.currentImage = pygame.transform.rotate(
                            self.originalImage,
                            -self.rotateAngle
                        )
                        self.image = self.currentImage

                        self.x -= 2.5
                        self.y += 2

                        if self.rotateAngle >= 90:
                            self.turned = 1

                    else:
                        gap_ok = (
                            self.index == 0 or
                            self.x > vehicles[d][lane][self.index - 1].x +
                            vehicles[d][lane][self.index - 1].currentImage.get_rect().width + movingGap or
                            self.y < vehicles[d][lane][self.index - 1].y - movingGap
                        )

                        if gap_ok:
                            self.x -= self.speed

            else:
                gap_ok = (
                    self.index == 0 or
                    self.y + height < vehicles[d][lane][self.index - 1].y - movingGap or
                    vehicles[d][lane][self.index - 1].turned == 1
                )

                can_go = self.crossed == 1 or (currentGreen == 1 and currentYellow == 0)

                if (self.y + height <= self.stop or can_go) and gap_ok:
                    self.y += self.speed

        elif d == 'left':
            if self.crossed == 0 and self.x < stopLines[d]:
                self.crossed = 1
                vehicles[d]['crossed'] += 1

            if self.willTurn == 1:
                if self.crossed == 0 or self.x > mid[d]['x']:
                    gap_ok = (
                        self.index == 0 or
                        self.x > vehicles[d][lane][self.index - 1].x +
                        vehicles[d][lane][self.index - 1].currentImage.get_rect().width + movingGap or
                        vehicles[d][lane][self.index - 1].turned == 1
                    )

                    can_go = self.crossed == 1 or (currentGreen == 2 and currentYellow == 0)

                    if (self.x >= self.stop or can_go) and gap_ok:
                        self.x -= self.speed

                else:
                    if self.turned == 0:
                        self.rotateAngle += rotationAngle
                        if self.rotateAngle > 90:
                            self.rotateAngle = 90

                        self.currentImage = pygame.transform.rotate(
                            self.originalImage,
                            -self.rotateAngle
                        )
                        self.image = self.currentImage

                        self.x -= 1.8
                        self.y -= 2.5

                        if self.rotateAngle >= 90:
                            self.turned = 1

                    else:
                        gap_ok = (
                            self.index == 0 or
                            self.y > vehicles[d][lane][self.index - 1].y +
                            vehicles[d][lane][self.index - 1].currentImage.get_rect().height + movingGap or
                            self.x > vehicles[d][lane][self.index - 1].x + movingGap
                        )

                        if gap_ok:
                            self.y -= self.speed

            else:
                gap_ok = (
                    self.index == 0 or
                    self.x > vehicles[d][lane][self.index - 1].x +
                    vehicles[d][lane][self.index - 1].currentImage.get_rect().width + movingGap or
                    vehicles[d][lane][self.index - 1].turned == 1
                )

                can_go = self.crossed == 1 or (currentGreen == 2 and currentYellow == 0)

                if (self.x >= self.stop or can_go) and gap_ok:
                    self.x -= self.speed

        elif d == 'up':
            if self.crossed == 0 and self.y < stopLines[d]:
                self.crossed = 1
                vehicles[d]['crossed'] += 1

            if self.willTurn == 1:
                if self.crossed == 0 or self.y > mid[d]['y']:
                    gap_ok = (
                        self.index == 0 or
                        self.y > vehicles[d][lane][self.index - 1].y +
                        vehicles[d][lane][self.index - 1].currentImage.get_rect().height + movingGap or
                        vehicles[d][lane][self.index - 1].turned == 1
                    )

                    can_go = self.crossed == 1 or (currentGreen == 3 and currentYellow == 0)

                    if (self.y >= self.stop or can_go) and gap_ok:
                        self.y -= self.speed

                else:
                    if self.turned == 0:
                        self.rotateAngle += rotationAngle
                        if self.rotateAngle > 90:
                            self.rotateAngle = 90

                        self.currentImage = pygame.transform.rotate(
                            self.originalImage,
                            -self.rotateAngle
                        )
                        self.image = self.currentImage

                        self.x += 1
                        self.y -= 1

                        if self.rotateAngle >= 90:
                            self.turned = 1

                    else:
                        gap_ok = (
                            self.index == 0 or
                            self.x < vehicles[d][lane][self.index - 1].x -
                            vehicles[d][lane][self.index - 1].currentImage.get_rect().width - movingGap or
                            self.y > vehicles[d][lane][self.index - 1].y + movingGap
                        )

                        if gap_ok:
                            self.x += self.speed

            else:
                gap_ok = (
                    self.index == 0 or
                    self.y > vehicles[d][lane][self.index - 1].y +
                    vehicles[d][lane][self.index - 1].currentImage.get_rect().height + movingGap or
                    vehicles[d][lane][self.index - 1].turned == 1
                )

                can_go = self.crossed == 1 or (currentGreen == 3 and currentYellow == 0)

                if (self.y >= self.stop or can_go) and gap_ok:
                    self.y -= self.speed


def initialize():
    global signals

    signals = []
    signals.append(TrafficSignal(0, defaultYellow, defaultGreen[0]))
    signals.append(TrafficSignal(defaultRed, defaultYellow, defaultGreen[1]))
    signals.append(TrafficSignal(defaultRed, defaultYellow, defaultGreen[2]))
    signals.append(TrafficSignal(defaultRed, defaultYellow, defaultGreen[3]))


def update_signal_display():
    if not signals:
        return

    for i in range(noOfSignals):
        if i == currentGreen:
            signals[i].signalText = "GO" if currentYellow == 0 else "YEL"
        else:
            signals[i].signalText = "---"


_stop_vehicle_generation = threading.Event()
_thread_id_counter = 0


def generate_vehicle_once():

    # Çok fazla araç birikmesini engelle
    if len(simulation) > 55:
        return

    direction_number = random.choices(
        population=[0, 1, 2, 3],

        # 0 = right -> orta
        # 1 = down  -> çok az
        # 2 = left  -> yoğun
        # 3 = up    -> az-orta

       weights=[0.25, 0.20, 0.35, 0.20],
        k=1
    )[0]

    direction = directionNumbers[direction_number]

    vehicle_class = random.choices(
        population=['car', 'bus', 'truck', 'bike', 'ambulance'],
        weights=[0.62, 0.10, 0.14, 0.09, 0.05],
        k=1
    )[0]

    Vehicle(
        lane=random.randint(0, 2),
        vehicleClass=vehicle_class,
        direction_number=direction_number,
        direction=direction
    )


def generateVehicles():

    while not _stop_vehicle_generation.is_set():

        generate_vehicle_once()

        _stop_vehicle_generation.wait(
            timeout=random.uniform(1.2, 2.2)
        )
        
def start_vehicle_generation():
    global _thread_id_counter

    _stop_vehicle_generation.clear()
    _thread_id_counter += 1

    threading.Thread(
        name=f"generateVehicles_{_thread_id_counter}",
        target=generateVehicles,
        daemon=True
    ).start()


def stop_vehicle_generation():
    _stop_vehicle_generation.set()
    time.sleep(0.7)


def update_simulation_step():
    to_remove = []

    for vehicle in list(simulation):
        vehicle.move()

        if vehicle.x < -300 or vehicle.x > 1700 or vehicle.y < -300 or vehicle.y > 1100:
            to_remove.append(vehicle)

    for vehicle in to_remove:
        simulation.remove(vehicle)

        d = vehicle.direction
        lane = vehicle.lane

        if vehicle in vehicles[d][lane]:
            vehicles[d][lane].remove(vehicle)

    for d in directionNumbers.values():
        for lane in [0, 1, 2]:
            for idx, vehicle in enumerate(vehicles[d][lane]):
                vehicle.index = idx



# === 2. get_ambulance_presence() fonksiyonunu tamamen değiştir ===
def get_ambulance_presence():
    global _ambulance_cache, _ambulance_cache_counter

    _ambulance_cache_counter += 1

    # Henüz 30 frame dolmadıysa son bilinen sonucu döndür
    if _ambulance_cache_counter % AMBULANCE_CACHE_INTERVAL != 0:
        return _ambulance_cache

    # Her 30 frame'de bir gerçek CNN çalıştır
    presence = []

    for direction in ['right', 'down', 'left', 'up']:
        found = False
        camera_rect = camera_zones[direction]

        for lane in [0, 1, 2]:
            for vehicle in vehicles[direction][lane]:
                if vehicle.crossed != 0:
                    continue

                vehicle_rect = pygame.Rect(
                    int(vehicle.x),
                    int(vehicle.y),
                    vehicle.currentImage.get_width(),
                    vehicle.currentImage.get_height()
                )

                if camera_rect.colliderect(vehicle_rect):
                    prediction = predict_vehicle_image(vehicle)
                    if prediction == "ambulance":
                        found = True
                        break

            if found:
                break

        presence.append(1 if found else 0)

    _ambulance_cache = presence
    return _ambulance_cache


def reset_ambulance_cache():
    global _ambulance_cache, _ambulance_cache_counter
    _ambulance_cache         = [0, 0, 0, 0]
    _ambulance_cache_counter = 0


# === 3. generateVehicles() içindeki wait süresini düşür ===
def generateVehicles():
    while not _stop_vehicle_generation.is_set():
        generate_vehicle_once()
        _stop_vehicle_generation.wait(timeout=random.uniform(0.2, 0.5))
        # 0.4-1.0 → 0.2-0.5: daha sık araç gelir, boşluk hissedilmez


# === 4. reset_simulation() içine ekle ===
def reset_simulation():
    global vehicles, currentGreen, nextGreen, currentYellow, spawn_x, spawn_y

    stop_vehicle_generation()

    vehicles = {
        'right': {0: [], 1: [], 2: [], 'crossed': 0},
        'down':  {0: [], 1: [], 2: [], 'crossed': 0},
        'left':  {0: [], 1: [], 2: [], 'crossed': 0},
        'up':    {0: [], 1: [], 2: [], 'crossed': 0}
    }
    simulation.empty()

    # Spawn koordinatlarını sıfırla
    spawn_x = {
        'right': [0,    0,    0   ],
        'down':  [755,  727,  697 ],
        'left':  [1400, 1400, 1400],
        'up':    [602,  627,  657 ]
    }
    spawn_y = {
        'right': [348, 370, 398],
        'down':  [0,   0,   0  ],
        'left':  [498, 466, 436],
        'up':    [800, 800, 800]
    }

    currentGreen  = random.randint(0, 3)
    nextGreen     = (currentGreen + 1) % 4
    currentYellow = 0

    reset_ambulance_cache()  # cache temizle
    initialize()


screen = None
background = None
redSignal = None
yellowSignal = None
greenSignal = None
font = None


def init_display():
    global screen, background, redSignal, yellowSignal, greenSignal, font

    if screen is not None:
        return

    background = pygame.image.load(os.path.join(BASE_PATH, 'images', 'intersection.png'))

    screen = pygame.display.set_mode((1400, 800))
    pygame.display.set_caption("DQN Traffic Light Control")

    redSignal = pygame.image.load(os.path.join(BASE_PATH, 'images', 'signals', 'red.png'))
    yellowSignal = pygame.image.load(os.path.join(BASE_PATH, 'images', 'signals', 'yellow.png'))
    greenSignal = pygame.image.load(os.path.join(BASE_PATH, 'images', 'signals', 'green.png'))

    font = pygame.font.Font(None, 25)


def render_simulation(action=None, reward=None, state=None):
    init_display()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

    screen.blit(background, (0, 0))

    update_signal_display()

    for i in range(noOfSignals):
        if i == currentGreen:
            img = yellowSignal if currentYellow == 1 else greenSignal
        else:
            img = redSignal

        screen.blit(img, signalCoods[i])

    for i in range(noOfSignals):
        label = font.render(str(signals[i].signalText), True, (255, 255, 255), (0, 0, 0))
        screen.blit(label, signalTimerCoods[i])

    for vehicle in simulation:
        screen.blit(vehicle.currentImage, (vehicle.x, vehicle.y))
        

    if state is not None:
        dir_names = {
            0: 'Doğu',
            1: 'Güney',
            2: 'Batı',
            3: 'Kuzey'
        }

        # Gerçek araç sayılarını hesapla
        east_queue = sum(len(vehicles['right'][lane]) for lane in [0, 1, 2])
        south_queue = sum(len(vehicles['down'][lane]) for lane in [0, 1, 2])
        west_queue = sum(len(vehicles['left'][lane]) for lane in [0, 1, 2])
        north_queue = sum(len(vehicles['up'][lane]) for lane in [0, 1, 2])

        total_queue = east_queue + south_queue + west_queue + north_queue

        lines = [
            f"Yeşil : {dir_names.get(currentGreen, '?')}",
            f"Aksiyon: {dir_names.get(action, '?')}",
            f"Ödül: {reward:.2f}" if reward is not None else "Ödül: -",
            f"Toplam Kuyruk: {total_queue}",
            f"Doğu Kuyruk: {east_queue}",
            f"Güney Kuyruk: {south_queue}",
            f"Batı Kuyruk: {west_queue}",
            f"Kuzey Kuyruk: {north_queue}",
        ]

        for idx, text in enumerate(lines):
            label = font.render(text, True, (255, 255, 255), None)
            screen.blit(label, (20, 20 + idx * 28))

    pygame.display.update()


def run_simulation():
    initialize()
    init_display()
    start_vehicle_generation()

    clock = pygame.time.Clock()

    while True:
        update_simulation_step()
        render_simulation()
        clock.tick(60)


if __name__ == "__main__":
    run_simulation()
