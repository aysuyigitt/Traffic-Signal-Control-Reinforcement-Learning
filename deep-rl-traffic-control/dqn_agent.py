import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

# Amaç: hangi trafik yönüne yeşil verilirse daha iyi sonuç alınacağını öğrenmek.
class DQN(nn.Module):

    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, x):
        return self.network(x)

# DQNAgent sınıfı, trafik ışığı kontrolünü öğrenen ajandır.
class DQNAgent:
   
    def __init__(self, state_size, action_size):
        # State boyutu: Ajanın çevreden aldığı bilgi sayısıdır. Örneğin trafik yoğunluğu + ambulans bilgileri.
        self.state_size = state_size
        self.action_size = action_size  # Action boyutu: Ajanın seçebileceği aksiyon sayısıdır.

        self.memory = deque(maxlen=2000)   # Ajanın yaşadığı deneyimler burada saklanır:
        
        # DQN öğrenme parametreleri

        self.gamma = 0.95  # Gelecekteki ödüllerin önem katsayısıdır. 0.95 değeri, ajanın sadece anlık ödülü değil gelecekteki trafik durumunu da dikkate almasını sağlar.
        self.epsilon = 1.0  # Epsilon-greedy keşif oranıdır. Başlangıçta 1.0 olduğu için ajan çoğunlukla rastgele karar verir.
        self.epsilon_min = 0.05   # Epsilon'un düşebileceği minimum değerdir. Ajan tamamen keşfi bırakmasın diye 0.05 olarak tutulur.
        self.epsilon_decay = 0.995  # Her replay sonrası epsilon'un ne kadar azalacağını belirler. Zamanla ajan rastgele seçim yerine öğrendiği kararları kullanır.
        self.learning_rate = 0.001   # Neural network öğrenme hızıdır.

        self.model = DQN(state_size, action_size) # her eğitim adımında güncellenen ana DQN ağıdır.
        
        # Target Network
        # Target model, hedef Q değerlerini hesaplamak için kullanılır. Online model sürekli güncellendiği için hedef değerler kararsız olabilir. Target network bu kararsızlığı azaltır.
        self.target_model = DQN(state_size, action_size)
        self.update_target_network()   

        self.target_update_freq = 50  
        self.replay_counter = 0        

        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.loss_fn = nn.MSELoss()

    # Bu fonksiyon online network ile target network ağırlıklarını eşitlemek için kullanılır. DQN eğitimini daha kararlı hale getirmek
    def update_target_network(self):
        self.target_model.load_state_dict(self.model.state_dict())
    
    # ajanın yaşadığı deneyimleri hafızaya kaydetmek
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    # DQN ajanın  trafik ışığı kararını verdiği yer 
    def act(self, state):
        if random.random() <= self.epsilon:
            return random.randrange(self.action_size)

        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            q_values = self.model(state_tensor)

        return torch.argmax(q_values).item()
    
    def update_epsilon(self):
        if self.epsilon > self.epsilon_min:
           self.epsilon *= self.epsilon_decay
           self.epsilon = max(self.epsilon, self.epsilon_min)

    def replay(self, batch_size):
        # Memory içinde yeterli deneyim yoksa eğitim yapma.
        if len(self.memory) < batch_size:
            return
        # Hafızadan rastgele deneyimler seçilir.
        minibatch = random.sample(self.memory, batch_size)

         # Her deneyim üzerinde öğrenme yapılır.
        for state, action, reward, next_state, done in minibatch:
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)

            # Online network'ün mevcut Q tahminlerini al.
            target = self.model(state_tensor).detach().clone()

              # Eğer episode bittiyse: gelecekte reward olmadığı için hedef direkt reward olur.
            if done:
                target[0][action] = reward
            else:
                  # Hedef Q değeri TARGET network üzerinden hesaplanır. Online network kullanılmaz çünkü hedef değerlerin daha stabil olması gerekir.
                with torch.no_grad():
                    next_q_values = self.target_model(next_state_tensor)
                target[0][action] = reward + self.gamma * torch.max(next_q_values)

            # Online network tahminini al ve loss hesapla
            output = self.model(state_tensor)
            loss = self.loss_fn(output, target)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

       # Belirli aralıklarla # online network ağırlıklar target network'e kopyalanır. Böylece hedef Q değerleri daha stabil olur.
        self.replay_counter += 1
        if self.replay_counter % self.target_update_freq == 0:
            self.update_target_network()