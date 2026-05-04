import styles from './page.module.css';

export default function Home() {
  return (
    <div className={styles.container}>
      <header className={styles.header}>
        <h1 className={styles.title}>
          Homework 3: DQN and its Variants
        </h1>
        <p className={styles.subtitle}>
          Interactive Report & Demonstration of Deep Q-Learning
        </p>
      </header>

      <main>
        
        {/* HW3-1 */}
        <section className={`${styles.section} ${styles.section1}`}>
          <h2 className={styles.sectionTitle}>
            1. Naive DQN (Static Mode)
          </h2>
          <div className={styles.prose}>
            <h3>Understanding Report</h3>
            <p>
              <strong>Basic DQN:</strong> Deep Q-Network (DQN) is a reinforcement learning algorithm that uses a neural network to approximate the Q-value function. The Q-value function estimates the expected future rewards for taking a particular action in a given state. In the static Gridworld environment, the player, goal, pit, and wall are in fixed positions, making it easy for the model to overfit and find the optimal path quickly.
            </p>
            <p>
              <strong>Experience Replay Buffer:</strong> To stabilize training and break the correlation between consecutive samples, an Experience Replay Buffer stores state transitions <code>(state, action, reward, next_state, done)</code>. Mini-batches are randomly sampled from this buffer to train the network, significantly improving sample efficiency and stability.
            </p>
          </div>
          <div className={styles.imageContainer}>
            <h4 className={styles.imageTitle}>Training Loss (Naive DQN)</h4>
            <img src="/naive_loss.png" alt="Naive DQN Loss" className={styles.plotImage} />
          </div>
        </section>

        {/* HW3-2 */}
        <section className={`${styles.section} ${styles.section2}`}>
          <h2 className={styles.sectionTitle}>
            2. Enhanced DQN Variants (Player Mode)
          </h2>
          <div className={styles.prose}>
            <h3>Comparison: Double DQN vs Dueling DQN</h3>
            <p>
              <strong>Double DQN:</strong> Naive DQN suffers from an overestimation bias because the same network is used to both select and evaluate the best action in the next state. Double DQN solves this by decoupling action selection and evaluation: the primary network chooses the action, and the target network evaluates its value. This leads to more accurate Q-value estimates.
            </p>
            <p>
              <strong>Dueling DQN:</strong> Instead of directly predicting Q-values, Dueling DQN separates the network into two streams: one estimates the State Value <code>V(s)</code>, and the other estimates the Advantage of each action <code>A(s, a)</code>. These streams are aggregated at the final layer. This helps the agent learn which states are valuable independent of the actions taken, which is especially useful when many actions do not affect the environment's state significantly.
            </p>
          </div>
          
          <div className={styles.grid}>
            <div className={styles.imageContainer}>
              <h4 className={styles.imageTitle}>Double DQN Loss</h4>
              <img src="/double_loss.png" alt="Double DQN Loss" className={styles.plotImage} />
            </div>
            <div className={styles.imageContainer}>
              <h4 className={styles.imageTitle}>Dueling DQN Loss</h4>
              <img src="/dueling_loss.png" alt="Dueling DQN Loss" className={styles.plotImage} />
            </div>
          </div>
        </section>

        {/* HW3-3 */}
        <section className={`${styles.section} ${styles.section3}`}>
          <h2 className={styles.sectionTitle}>
            3. Enhance DQN (Random Mode) with PyTorch Lightning
          </h2>
          <div className={styles.prose}>
            <h3>Training Tips & Techniques</h3>
            <p>
              For the fully random Gridworld mode (where player, goal, pit, and wall spawn randomly), the state space is much larger. We implemented the model using <strong>PyTorch Lightning</strong> for scalable and clean training code. We incorporated several training techniques:
            </p>
            <ul className={styles.list}>
              <li><strong>Gradient Clipping:</strong> Used to prevent exploding gradients by clipping the gradients' norm to a maximum value of 1.0. This stabilizes training in highly dynamic environments.</li>
              <li><strong>Learning Rate Scheduling:</strong> We applied a StepLR scheduler (<code>gamma=0.9</code> every 100 epochs) to decay the learning rate gradually, allowing the model to make finer adjustments as it approaches convergence.</li>
              <li><strong>Epsilon Decay:</strong> Gradual reduction of the exploration rate (epsilon) ensures the agent transitions smoothly from exploring random actions to exploiting its learned policy.</li>
            </ul>
          </div>
          <div className={styles.imageContainer}>
            <h4 className={styles.imageTitle}>PyTorch Lightning Structure Snippet</h4>
            <pre className={styles.codeBlock}>
{`class LightningDQN(pl.LightningModule):
    def configure_optimizers(self):
        optimizer = optim.Adam(self.net.parameters(), lr=1e-3)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.9)
        return [optimizer], [scheduler]
        
# Trainer setup
trainer = pl.Trainer(max_epochs=10, gradient_clip_val=1.0)`}
            </pre>
          </div>
        </section>
      </main>

      <footer className={styles.footer}>
        Designed for Vercel Deployment • Reinforcement Learning Demo
      </footer>
    </div>
  );
}
