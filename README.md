# Homework 3: DQN and its Variants

這是一份針對 Deep Q-Network (DQN) 及其變體的實作與比較專案，並搭配了一個供 Vercel 部署的精美展示網頁。本專案以《Deep Reinforcement Learning in Action》的 Gridworld 為基礎環境。

## 📂 專案結構

- `train_models.py`：包含基礎 DQN (Naive DQN)、Double DQN 以及 Dueling DQN 的實作，並針對 `static` 與 `player` 模式進行訓練。
- `train_lightning.py`：基於 **PyTorch Lightning** 框架實作的 DQN，加入了各項 Training Tips，並針對難度較高的 `random` 模式進行訓練。
- `Gridworld.py` & `GridBoard.py`：從官方 repository 移植的 Gridworld 基礎環境程式碼。
- `webapp/`：基於 Next.js 所構建的前端展示網頁，用以總結本作業的理解報告，並視覺化訓練的 Loss 收斂狀況，設計已滿足 Vercel 部署需求。

---

## 🚀 環境與執行方式

1. **安裝相依套件**
   確保你的環境已安裝 Python，接著安裝所需套件：
   ```bash
   pip install torch torchvision torchaudio pytorch-lightning matplotlib numpy pandas
   ```

2. **執行訓練腳本以產生 Loss 圖表**
   ```bash
   python train_models.py
   python train_lightning.py
   ```
   執行後，腳本會將模型訓練過程中的 Loss 曲線匯出成 PNG 圖片，並自動存入 `webapp/public/` 資料夾，供前端網頁渲染使用。

3. **啟動 Web Demo (Next.js)**
   前往 `webapp` 資料夾並啟動本地伺服器：
   ```bash
   cd webapp
   npm install
   npm run dev
   ```
   打開瀏覽器存取 `http://localhost:3000` 即可預覽精美的總結報告。

---

## 🧠 實作過程與理論理解 (Process)

### HW3-1: Naive DQN (Static Mode)
* **實作內容**：在簡單的靜態環境中（起點、終點、陷阱與牆壁位置固定），我們使用了標準的 DQN 配合 **Experience Replay Buffer**。
* **重點理解**：基本的 DQN 網路透過預測各 action 的 Q-value 來指引 agent 的行動。加入 Experience Replay 能打破樣本之間的時間相關性，並允許我們重複利用過去的經驗進行 mini-batch 更新，大幅提高了樣本效率與訓練穩定性。

### HW3-2: Enhanced DQN Variants (Player Mode)
在此模式下，Player 的初始位置為隨機，提升了環境複雜度。我們實作並比較了兩種變體：
* **Double DQN**：基礎 DQN 經常會出現過度估計 (overestimation bias) 的現象，因為它同時使用同一個神經網路來「選擇動作」與「評估價值」。Double DQN 透過分離這兩者（由 Main net 決定動作，Target net 評估價值）有效修正了偏差，獲得更準確的 Q-value。
* **Dueling DQN**：將神經網路的末端切分為兩條支流——一條估計狀態本身的價值 $V(s)$，另一條估計每個動作的優勢 $A(s, a)$。這讓模型可以在「動作不影響結果」的狀態下，專注學習狀態本身的價值，進而提升收斂速度與策略穩定性。

### HW3-3: PyTorch Lightning 與 Training Tips (Random Mode)
針對最困難的完全隨機環境，我們將架構重構為 **PyTorch Lightning** 模組 (`LightningDQN`)，藉此獲得更簡潔且易於擴展的訓練迴圈。
* **整合的訓練技巧**：
  1. **Gradient Clipping (梯度裁剪)**：利用 PyTorch Lightning 設定 `gradient_clip_val=1.0`，避免在高度隨機環境下產生 exploding gradients，大幅提升訓練穩健性。
  2. **Learning Rate Scheduling (學習率排程)**：導入 `StepLR`，讓學習率隨 epoch 遞減 (gamma=0.9)，幫助模型在訓練後期做更細緻的收斂。
  3. **Epsilon Decay (探索率衰減)**：平滑過渡從「探索」到「利用」的過程，避免陷入局部最佳解。

---

## 🎯 結論與發現 (Conclusion)

1. **Experience Replay 是不可或缺的基石**：沒有 Buffer，純粹的 online learning 會讓模型陷入不穩定的震盪，難以收斂。
2. **Double 與 Dueling 顯著提升效能**：
   * 在隨機出生點 (Player mode) 的環境中，Double DQN 產生的 Q 值更為保守且合理。
   * Dueling DQN 在此類 Gridworld 任務中表現卓越，特別是有許多狀態下，不管怎麼走都會遇到平庸的 Reward 時，它能迅速學會如何識別好壞狀態。
3. **框架升級與工程優化**：PyTorch Lightning 封裝了複雜的訓練迴圈，並能輕鬆開關如 Gradient Clipping 等訓練技巧。加入 LR Scheduler 與 Clip 後，Loss 的震盪幅度明顯降低，模型在 Random mode 中的抗干擾能力大增。

---

## 🌐 部署到 Vercel (Deployment)

1. 將整個 `DRL_HW3` 或單獨的 `webapp` 目錄推送到你的 GitHub repository。
2. 登入 [Vercel](https://vercel.com/)，點擊 **Add New Project**。
3. 匯入你的 repository，將 Root Directory 設置為 `webapp`。
4. 點擊 **Deploy**，等待編譯完成後，即可獲得線上 Demo 網址。
