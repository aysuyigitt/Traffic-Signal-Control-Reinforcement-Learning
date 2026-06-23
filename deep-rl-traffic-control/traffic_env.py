import gymnasium as gym
from gymnasium import spaces
import numpy as np
import sys
import pygame

sys.path.append("Basic-Traffic-Intersection-Simulation-main")
import traffic_env_base as sim

# TrafficEnv sınıfı Gymnasium ortamından türetilmiştir.
# Bu sınıf, Pygame ile çalışan trafik simülasyonunu Reinforcement Learning (DQN) algoritmasının anlayabileceği  standart bir RL ortamına dönüştürür.
# DQN ajanı bu ortam ile:  state (durum) alır - action (aksiyon) seçer - reward (ödül/ceza) kazanır - yeni state'e geçer
# Böylece ajan zamanla hangi yöne yeşil ışık vermesi gerektiğini öğrenir.
class TrafficEnv(gym.Env):

    def __init__(self):

        # Gymnasium'un temel environment yapısını başlatır. Böylece TrafficEnv sınıfı resmi bir RL ortamı haline gelir.
        super(TrafficEnv, self).__init__()

        sim.initialize()
        sim.init_display()
        
        # Pygame simülasyonlarında frame akışını kontrol etmezsen araçlar çok hızlı veya dengesiz hareket edebilir.
        self.clock = pygame.time.Clock() 

        # Zamanlama parametreleri - trafik ışığı sürelerini yönetir. # DQN ajanı bir aksiyon seçtiğinde simülasyonun kaç frame ilerleyeceğini belirler.
        self.frames_per_step = 2
        self.yellow_frames = 1
        self.min_green_steps = 5
        self.green_step_counter = 0
        self.ambulance_wait_time = 0

        self.render_mode = True

        self.current_action = 0  # DQN ajanının son seçtiği yön bilgisini tutar.
        self.last_reward = 0.0   # Son hesaplanan reward değerini saklar.

        # Önceki durum bilgileri 
        self.previous_total_queue = 0 # Bir önceki step'teki toplam araç kuyruğu. Trafik yoğunluğu artıyor mu azalıyor mu anlamak.
        self.previous_crossed_total = 0  # Bir önceki step'teki toplam geçen araç sayısı.
        self.previous_queues = np.zeros(4, dtype=np.float32)

        # Bekleme tahmini -  # Araçların tahmini toplam bekleme yükünü temsil eder.Gerçek akıllı trafik sistemlerinde: sadece araç sayısı değil  araçların ne kadar beklediği de önemlidir.
        self.estimated_waiting_time = 0.0 

        # 4 yön: East, South, West, North - Ajanın 4 aksiyonu var:
        self.action_space = spaces.Discrete(4)

        # ajanın çevreden hangi bilgileri görebileceğini tanımlar.
        self.observation_space = spaces.Box(
            low=0,
            high=1000,
            shape=(13,),
            dtype=np.float32
        )

    # Bu fonksiyon, DQN ajanının kavşaktaki yoğunluğu görebilmesi için her yöndeki kuyruk uzunluklarını hesaplar. Ajan bu bilgiler sayesinde: - hangi yön yoğun? - hangi yöne öncelik verilmeli? kararını öğrenebilir.
    def get_queue_lengths(self):
     
        east = sum(len(sim.vehicles['right'][lane]) for lane in [0, 1, 2]) #  EAST (RIGHT) yönündeki toplam araç sayısı
        south = sum(len(sim.vehicles['down'][lane]) for lane in [0, 1, 2]) # SOUTH (DOWN) yönündeki toplam araç sayısı
        west = sum(len(sim.vehicles['left'][lane]) for lane in [0, 1, 2])  # WEST (LEFT) yönündeki toplam araç sayısı
        north = sum(len(sim.vehicles['up'][lane]) for lane in [0, 1, 2])   # NORTH (UP) yönündeki toplam araç sayısı

        return np.array([east, south, west, north], dtype=np.float32)

    # Kavşaktan geçen toplam araç sayısını hesaplıyor.
    def get_total_crossed(self):
       
        return (
            sim.vehicles['right']['crossed'] +
            sim.vehicles['down']['crossed'] +
            sim.vehicles['left']['crossed'] +
            sim.vehicles['up']['crossed']
        )
    
    # Bu fonksiyon, DQN ajanına verilecek state (durum) vektörünü oluşturur. Ajan çevreyi doğrudan görmez. Bunun yerine trafik durumunu temsil eden bu sayısal state'i kullanır.
    # Bu state sayesinde ajan:- hangi yön yoğun? - trafik artıyor mu? - araç geçişi var mı? - ambulans hangi yönde? bilgilerini öğrenebilir.
    # trafik ortamını DQN ajanına sayısal state olarak aktarmaktır
    def get_state(self):
      
        queues = self.get_queue_lengths()  # Yön bazlı araç kuyruklarını alır.
        total_queue = float(np.sum(queues)) # kavşaktaki toplam trafik yoğunluğu

        queue_trend = total_queue - self.previous_total_queue # Yön bazlı araç kuyruklarını alır.

        current_crossed_total = self.get_total_crossed() # Toplam geçen araç sayısını alır.
        passed_vehicles = current_crossed_total - self.previous_crossed_total # kaç araç kavşaktan geçti?
        ambulance_presence = sim.get_ambulance_presence()

        # DQN ajanına verilecek state vektörü oluşturulur.
        state = np.array([
            queues[0],
            queues[1],
            queues[2],
            queues[3], 
            sim.currentGreen, # Şu an hangi yön yeşil?
            total_queue,  # Toplam trafik yoğunluğu
            queue_trend,
            passed_vehicles, # Kavşaktan geçen araç sayısı
            self.estimated_waiting_time, #araçların toplam bekleme süresi

            ambulance_presence[0],
            ambulance_presence[1],
            ambulance_presence[2],
            ambulance_presence[3]

        ], dtype=np.float32)

        # Normalizasyon- DQN daha stabil öğrenir
        state[0] /= 20.0  
        state[1] /= 20.0  
        state[2] /= 20.0  
        state[3] /= 20.0 
        state[4] /= 3.0    
        state[5] /= 80.0  
        state[6] /= 20.0  
        state[7] /= 10.0  
        state[8]  = min(state[8] / 1000.0, 1.0) 

        return state

    # Reward fonksiyonu, DQN ajanının nasıl davranacağını öğretir.
    # Amaç: - Trafiği azaltmak - Araç akışını artırmak - Yoğun yöne öncelik vermek - Ambulansa öncelik vermek
    def calculate_reward(self):
        queues = self.get_queue_lengths()
        current_phase = sim.currentGreen
        ambulance_presence = sim.get_ambulance_presence()

        total_queue = float(np.sum(queues))
        queue_trend = total_queue - self.previous_total_queue
        passed_vehicles = self.get_total_crossed() - self.previous_crossed_total
        estimated_waiting_time = self.estimated_waiting_time

        green_q = queues[current_phase]
        max_q = max(queues) if total_queue > 0 else 0

        reward = 0.0
        

        # Ambulans önceliği
        if np.sum(ambulance_presence) > 0:
            if ambulance_presence[current_phase] == 1:
                reward += 25.0
            else:
                reward -= 25.0

        # Araç geçişi: en önemli normal trafik ödülü
        reward += passed_vehicles * 3.0

        # En yoğun yöne yeşil verildiyse ek ödül
        if green_q == max_q and max_q > 0:
            reward += 3.0

        # Araç geçmiyorsa ama trafik varsa ceza
        if passed_vehicles <= 0 and total_queue > 0:
            reward -= 1.0

        # Toplam kuyruk cezası - Toplam kuyruk büyüdükçe reward değeri azaltılmaktadır.
        reward -= total_queue *  0.10

        # Kuyruk artışı / azalışı
        if queue_trend > 0:
            reward -= queue_trend * 0.30

        if queue_trend < 0:
            reward += abs(queue_trend) * 0.40

        # Boş yöne yeşil verilirse ceza
        if green_q == 0 and total_queue > 0:
            reward -= 2.0

        # Daha yoğun yön varken az yoğun yöne yeşil verdiyse ceza
        if max_q - green_q >= 5:
            reward -= 4.0

        # Waiting time cezası sınırlandırıldı
        reward -= min(estimated_waiting_time * 0.001, 5.0)

        return reward

    # Her yeni episode başladığında ortamı sıfırlar. Önceki episode'dan kalan trafik durumlarının yeni eğitimi etkilemesini engellemek.
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        sim.reset_simulation()
        sim.start_vehicle_generation()

        self.green_step_counter = 0
        self.current_action = sim.currentGreen
        self.last_reward = 0.0
        self.ambulance_wait_time = 0

        self.previous_total_queue = 0
        self.previous_crossed_total = self.get_total_crossed()
        self.previous_queues = np.zeros(4, dtype=np.float32)
        self.estimated_waiting_time = 0.0

        queues = self.get_queue_lengths()
        self.previous_total_queue = float(np.sum(queues))
        self.previous_queues = queues.copy()

        state = self.get_state()

        return state, {} 

    # # DQN ajanının seçtiği action'ı simülasyona uygular.
    def step(self, action):

        action = int(action)

         # Eğer mevcut yeşil ışık minimum süre kadar yandıysa ve ajan farklı bir yön seçtiyse,trafik ışığı değiştirilebilir.
        if self.green_step_counter >= self.min_green_steps and action != sim.currentGreen:

            sim.currentYellow = 1
            
            # Sarı ışık süresi boyunca simülasyon çalışmaya devam eder. Araçlar hareket eder ve ekran güncellenir.
            for _ in range(self.yellow_frames):
                sim.update_simulation_step()
                if self.render_mode:
                    sim.render_simulation(
                        action=action,
                        reward=self.last_reward,
                        state=self.get_state()
                    )
                    self.clock.tick(240)

            sim.currentYellow = 0
            sim.currentGreen = action
            self.current_action = action
            self.green_step_counter = 0

        # Yeşil faz
        for _ in range(self.frames_per_step):
            sim.update_simulation_step()
            if self.render_mode:
                sim.render_simulation(
                    action=action,
                    reward=self.last_reward,
                    state=self.get_state()
                )
                self.clock.tick(60)

        self.green_step_counter += 1

        # Yeni state
        next_state = self.get_state()

        # Bekleme tahmini:
        # Her step sonunda kuyruktaki araç sayısı kadar bekleme birikir.
        raw_total_queue = float(np.sum(self.get_queue_lengths()))
        self.estimated_waiting_time += raw_total_queue

        ambulance_presence = sim.get_ambulance_presence()

        for direction in range(4):
            if ambulance_presence[direction] == 1 and sim.currentGreen != direction:
                self.ambulance_wait_time += 1
                
        # Reward hesapla
        reward = self.calculate_reward()
        self.last_reward = reward

        # Önceki değerleri güncelle
        self.previous_total_queue = raw_total_queue
        self.previous_crossed_total = self.get_total_crossed()
        self.previous_queues = self.get_queue_lengths().copy()

        terminated = False
        truncated = False

        return next_state, reward, terminated, truncated, {}

    # DQN ajanının verdiği kararları görsel olarak göstermek.

    def render(self):
        sim.render_simulation(
            action=self.current_action,
            reward=self.last_reward,
            state=self.get_state()
        )