import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from Gridworld import Gridworld
import random
import os

# Create directory for outputs
os.makedirs("webapp/public", exist_ok=True)

class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)

class NaiveDQN(nn.Module):
    def __init__(self, input_dim=64, output_dim=4):
        super(NaiveDQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 150)
        self.fc2 = nn.Linear(150, 100)
        self.fc3 = nn.Linear(100, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class DuelingDQN(nn.Module):
    def __init__(self, input_dim=64, output_dim=4):
        super(DuelingDQN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 150)
        
        # Value stream
        self.val_fc = nn.Linear(150, 100)
        self.val = nn.Linear(100, 1)
        
        # Advantage stream
        self.adv_fc = nn.Linear(150, 100)
        self.adv = nn.Linear(100, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        
        val = torch.relu(self.val_fc(x))
        val = self.val(val)
        
        adv = torch.relu(self.adv_fc(x))
        adv = self.adv(adv)
        
        # Q(s, a) = V(s) + (A(s, a) - mean(A(s, a)))
        return val + (adv - adv.mean(dim=1, keepdim=True))

def train_dqn(env_mode='static', model_type='naive', double=False, epochs=1000):
    env = Gridworld(size=4, mode=env_mode)
    action_set = {0: 'u', 1: 'd', 2: 'l', 3: 'r'}
    
    if model_type == 'dueling':
        model = DuelingDQN()
        target_model = DuelingDQN()
    else:
        model = NaiveDQN()
        target_model = NaiveDQN()
        
    target_model.load_state_dict(model.state_dict())
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    buffer = ReplayBuffer(1000)
    
    batch_size = 32
    gamma = 0.9
    epsilon = 1.0
    epsilon_decay = 0.99
    epsilon_min = 0.1
    sync_freq = 50
    
    losses = []
    
    for epoch in range(epochs):
        if env_mode == 'static':
            env.initGridStatic()
        elif env_mode == 'player':
            env.initGridPlayer()
        else:
            env.initGridRand()
            
        state_ = env.board.render_np().reshape(1, 64)
        state = state_ + np.random.rand(1, 64) / 10.0 # add noise like in DRL in Action
        
        done = False
        step = 0
        while not done and step < 50:
            step += 1
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                qval = model(torch.FloatTensor(state))
                action = torch.argmax(qval).item()
                
            env.makeMove(action_set[action])
            reward = env.reward()
            
            next_state_ = env.board.render_np().reshape(1, 64)
            next_state = next_state_ + np.random.rand(1, 64) / 10.0
            
            if reward == 10 or reward == -10:
                done = True
                
            buffer.push(state[0], action, reward, next_state[0], done)
            state = next_state
            
            if len(buffer) > batch_size:
                s, a, r, s_next, d = buffer.sample(batch_size)
                
                s = torch.FloatTensor(s)
                a = torch.LongTensor(a)
                r = torch.FloatTensor(r)
                s_next = torch.FloatTensor(s_next)
                d = torch.BoolTensor(d)
                
                if double:
                    q_next_actions = model(s_next).argmax(dim=1)
                    q_next = target_model(s_next).gather(1, q_next_actions.unsqueeze(1)).squeeze(1)
                else:
                    q_next = target_model(s_next).max(dim=1)[0]
                
                q_target = r + gamma * q_next * (~d)
                q_val = model(s).gather(1, a.unsqueeze(1)).squeeze(1)
                
                loss = criterion(q_val, q_target.detach())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                losses.append(loss.item())
                
        if epoch % sync_freq == 0:
            target_model.load_state_dict(model.state_dict())
            
        if epsilon > epsilon_min:
            epsilon *= epsilon_decay
            
    return losses

# Train models
print("Training Naive DQN (Static)...")
naive_losses = train_dqn('static', 'naive', double=False, epochs=1500)
plt.plot(naive_losses)
plt.title('Naive DQN Loss (Static Mode)')
plt.savefig('webapp/public/naive_loss.png')
plt.clf()

print("Training Double DQN (Player)...")
double_losses = train_dqn('player', 'naive', double=True, epochs=2000)
plt.plot(double_losses)
plt.title('Double DQN Loss (Player Mode)')
plt.savefig('webapp/public/double_loss.png')
plt.clf()

print("Training Dueling DQN (Player)...")
dueling_losses = train_dqn('player', 'dueling', double=False, epochs=2000)
plt.plot(dueling_losses)
plt.title('Dueling DQN Loss (Player Mode)')
plt.savefig('webapp/public/dueling_loss.png')
plt.clf()
