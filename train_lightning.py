import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pytorch_lightning as pl
import matplotlib.pyplot as plt
from Gridworld import Gridworld
import random
import os
from torch.utils.data import DataLoader, IterableDataset

os.makedirs("webapp/public", exist_ok=True)

class RLDataset(IterableDataset):
    def __init__(self, buffer, sample_size: int):
        self.buffer = buffer
        self.sample_size = sample_size

    def __iter__(self):
        for _ in range(self.sample_size):
            yield self.buffer.sample(1)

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
        return state[0], action[0], reward[0], next_state[0], done[0]

    def __len__(self):
        return len(self.buffer)

class LightningDQN(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.env = Gridworld(size=4, mode='random')
        self.action_set = {0: 'u', 1: 'd', 2: 'l', 3: 'r'}
        
        self.net = nn.Sequential(
            nn.Linear(64, 150),
            nn.ReLU(),
            nn.Linear(150, 100),
            nn.ReLU(),
            nn.Linear(100, 4)
        )
        
        self.target_net = nn.Sequential(
            nn.Linear(64, 150),
            nn.ReLU(),
            nn.Linear(150, 100),
            nn.ReLU(),
            nn.Linear(100, 4)
        )
        self.target_net.load_state_dict(self.net.state_dict())
        
        self.buffer = ReplayBuffer(2000)
        self.gamma = 0.9
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.batch_size = 64
        
        # training tricks
        # Gradient clipping is supported by PL naturally (gradient_clip_val)
        # Learning rate scheduling
        self.state = self.get_state()
        self.populate_buffer(100) # fill some initial experience
        
    def get_state(self):
        state_ = self.env.board.render_np().reshape(1, 64)
        state = state_ + np.random.rand(1, 64) / 10.0
        return state[0]
        
    def populate_buffer(self, steps):
        for _ in range(steps):
            action = random.randint(0, 3)
            self.env.makeMove(self.action_set[action])
            reward = self.env.reward()
            next_state = self.get_state()
            done = reward == 10 or reward == -10
            self.buffer.push(self.state, action, reward, next_state, done)
            if done:
                self.env.initGridRand()
                self.state = self.get_state()
            else:
                self.state = next_state
                
    def forward(self, x):
        return self.net(x)
        
    def configure_optimizers(self):
        optimizer = optim.Adam(self.net.parameters(), lr=1e-3)
        # Add learning rate scheduler
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.9)
        return [optimizer], [scheduler]
        
    def train_dataloader(self):
        dataset = RLDataset(self.buffer, 1000)
        return DataLoader(dataset, batch_size=self.batch_size)
        
    def training_step(self, batch, batch_idx):
        s, a, r, s_next, d = batch
        s = s.float()
        a = a.long()
        r = r.float()
        s_next = s_next.float()
        d = d.bool()
        
        # Act
        if random.random() < self.epsilon:
            action = random.randint(0, 3)
        else:
            qval = self.net(torch.FloatTensor(self.state).unsqueeze(0))
            action = torch.argmax(qval).item()
            
        self.env.makeMove(self.action_set[action])
        reward = self.env.reward()
        next_state = self.get_state()
        done = reward == 10 or reward == -10
        self.buffer.push(self.state, action, reward, next_state, done)
        
        if done:
            self.env.initGridRand()
            self.state = self.get_state()
        else:
            self.state = next_state
            
        # Update target net occasionally
        if self.global_step % 100 == 0:
            self.target_net.load_state_dict(self.net.state_dict())
            
        # DQN Loss
        q_next = self.target_net(s_next).max(dim=1)[0]
        q_target = r + self.gamma * q_next * (~d)
        q_val = self.net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        
        loss = nn.MSELoss()(q_val, q_target.detach())
        self.log('train_loss', loss)
        return loss
        
    def on_train_epoch_end(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

# Train Lightning Model
if __name__ == "__main__":
    print("Training PyTorch Lightning DQN (Random)...")
    model = LightningDQN()
    trainer = pl.Trainer(max_epochs=10, gradient_clip_val=1.0)  # use gradient clipping
    trainer.fit(model)
    print("Training finished.")
