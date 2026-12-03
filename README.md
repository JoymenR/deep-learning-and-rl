# Deep learning and reinforcement learning

Three notebooks from the deep learning and reinforcement learning module of my B.Tech in Software Engineering (UCAM, BDSE programme), July to September 2024:
- a **CNN image classifier**
- **Deep Q-Network agents** on two control problems
- a **dense neural network** for regression

| Notebook | What it does | Result |
|---|---|---|
| [`cnn_fruits_and_dqn_acrobot.ipynb`](cnn_fruits_and_dqn_acrobot.ipynb) | Final assignment: a CNN that tells apples from bananas, plus a DQN agent that learns Acrobot | **92% validation accuracy**; Acrobot solved in about 80 steps instead of failing at 500 |
| [`dqn_cartpole.ipynb`](dqn_cartpole.ipynb) | A DQN agent that learns to balance CartPole | **199.97/200** average over 100 test episodes (random play scores 16 to 31) |
| [`dense_nn_house_prices.ipynb`](dense_nn_house_prices.ipynb) | A dense network that predicts house prices from block-level data | A useful failure; see below |

## 1. CNN image classifier: apple or banana

| Training samples | |
|---|---|
| ![Apples](images/sample_apples.png) | ![Bananas](images/sample_bananas.png) |

- **Data.** About 100 training and 25 validation photos in `train/` and `valid/` folders, one sub-folder per class. They were loaded with Keras `ImageDataGenerator`, resized to 200×200 and scaled to the 0–1 range.
- **Model.** Three convolution and max-pooling blocks (32, 64 and 128 filters), then a 128-unit dense layer and a softmax output. It was trained with Adam at a learning rate of 1e-4.
- **Result.** Validation accuracy climbed from 44% to 81% over the logged epochs. The final evaluation reached **92% validation accuracy** with a validation loss of 0.16.

![ROC curve](images/roc_curve.png)

The ROC curve in the notebook reports an AUC of 0.72, below what 92% accuracy suggests. The reason is that the validation generator shuffles its images, so the predicted probabilities and `valid_generator.classes` came out in different orders. It's a classic evaluation bug, and I now set `shuffle=False` whenever I compute metrics from a generator.

## 2. Deep Q-Network agents (Gym and keras-rl2)

**Acrobot-v1.** The task is to swing a two-link arm above a line, and every step costs -1.
- **Random play** never succeeds: every episode runs to the 500-step limit.
- **The agent** uses a DQN with two 24-unit hidden layers, a Boltzmann exploration policy and a 50,000-step replay memory.
- **Result:** after 50,000 training steps it reaches the goal in about **60 to 100 steps**, with episode rewards of -62 to -94.
- **Saving:** the weights were saved, reloaded and re-tested with the same results.

![Acrobot episode rewards](images/acrobot_rewards.png)

**CartPole-v0.** The task is to keep a pole upright on a moving cart.
- **Random play** scores 16 to 31 per episode.
- **The trained agent** averages 199.97 out of 200 over 100 test episodes, reaching the maximum in all but one.

This notebook follows the standard keras-rl2 DQN tutorial structure, and I wrote up what each step does.

## 3. Dense neural network for house prices

- **Data.** A block-level housing table (`block-housing.csv`, included); the model predicts `price`.
- **Model.** Two 100-unit ReLU layers and a linear output, trained for 100 epochs on MinMax-scaled features.
- **Result.** The test mean absolute error stayed very high, at about 4.75 million in price units.

The notebook ends with my analysis of why and what to try next:
- scale the target
- compare against a linear-regression baseline
- add regularisation
- tune the network size and learning rate

I kept it in because spotting a model that hasn't learned is a core skill.

## What I learned

- **CNN fundamentals:** convolution, pooling, data generators and normalisation, and how quickly a model overfits a tiny image set.
- **Evaluation hygiene:** align predictions with labels (`shuffle=False`) before computing ROC, AUC or any metric.
- **Reinforcement learning concepts:**
  - states, actions and rewards
  - exploration with a Boltzmann policy
  - experience replay
  - target networks
  - comparing the trained agent against random play
- **Practical engineering:** RL libraries need exact versions. keras-rl2 required TensorFlow 2.15 and the legacy Adam optimizer, and the Gym API changed under me.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook
```

**Fruit photos:** the CNN notebook was written for Google Colab and expects the fruit photos as `train.zip` and `valid.zip` in `/content/data/`. The photos aren't included here.

**Charts and outputs:** every notebook is saved with its outputs, so you can see them on GitHub without running anything.

## Tools

Python, TensorFlow and Keras, keras-rl2, OpenAI Gym, scikit-learn, NumPy, pandas, Matplotlib, Jupyter and Google Colab.
