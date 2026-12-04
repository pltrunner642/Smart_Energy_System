# Smart Grid Digital Twin Simulation - Analysis & Guide

## Project Analysis

This project implements a **Smart Grid Energy Management System** using Deep Reinforcement Learning (DRL). It consists of two main parts:
1.  **Backend (Python)**:
    -   `sac_agent.py`: A Soft Actor-Critic (SAC) reinforcement learning agent.
    -   `env.py`: Needs a gym-compatible environment simulating the microgrid (Grid, Battery, Renewables).
    -   `server.py`: A Flask bridge that loads the trained agent and exposes it via an API.
    -   `train.py`: Script to train the DRL agent (results saved to `checkpoints/`).
2.  **Frontend (HTML/JS)**:
    -   `smart_grid_digital_twin.html`: A visual "Digital Twin" of a room that sends user inputs (Time, Weather) to the backend and visualizes the agent's decision (Bulb Color, Decision Panel).

### How It Works
-   The **UI** captures the state (Time: 12:00, Weather: Sunny, Battery: 80%).
-   It sends this to **`server.py`**.
-   **`server.py`** converts this to a state vector `[SOC, Load, Renewable, Price, Carbon, Time]`.
-   The **DRL Agent** (`RMOSAC`) predicts the optimal action (Charge/Discharge).
-   The server returns the decision (e.g., "Use Solar", "Use Battery") to the UI.
-   The **Bulb** glows the corresponding color.

---

## How to Run & Test

### Prerequisites
Make sure dependencies are installed:
```bash
pip install flask flask-cors pandas numpy gymnasium torch openpyxl
```

### Step 1: Start the Backend Server
1.  Open a terminal in the project folder:
    `c:\Users\Sriram Suresh\OneDrive\Documents\CIP_Project`
2.  Run the Flask server:
    ```bash
    python server.py
    ```
3.  Wait for the message: `Running on http://0.0.0.0:5000`.

### Step 2: Open the Simulation
1.  Go to the project folder in File Explorer.
2.  Double-click **`smart_grid_digital_twin.html`** to open it in your browser.

### Step 3: Verify & Test
Perform these actions to test the DRL logic:

1.  **Test Solar (Daylight)**:
    -   Set **Time** to `12` (Noon).
    -   Set **Weather** to `Sunny`.
    -   **Expected**: Bulb glows **Yellow** (Solar). Decision: "Solar".

2.  **Test Battery (Night)**:
    -   Set **Time** to `22` (10 PM).
    -   Set **Battery** to `90%`.
    -   **Expected**: Bulb glows **Orange** (Battery). Decision: "Battery".

3.  **Test Grid (Empty Battery)**:
    -   Set **Battery** to `0%`.
    -   Set **Time** to `22` (10 PM).
    -   **Expected**: Bulb glows **White** (Grid). Decision: "Grid".

4.  **Test Wind**:
    -   Set **Weather** to `Windy`.
    -   **Expected**: Bulb glows **Blue-White** (Wind).

### Troubleshooting
-   **Server Crash**: If `server.py` errors, check that `CIP_mini_dataset.xlsx` exists and `pandas` is installed.
-   **Connection Error**: If the UI says "Error connecting", ensure `server.py` is running in the background.
