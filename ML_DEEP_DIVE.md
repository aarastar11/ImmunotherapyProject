# Deep Dive: Understanding Risk, Patterns, and Context in FAERS Analysis

This document expands on the specific machine learning concepts of **Risk**, **Patterns**, and **Context** used in your Immunotherapy project. These are the "smart" features that help the model predict safety problems before they officially happen.

---

## **1. Risk Features (The "Cliff Edge")**
Think of the FDA Signal Threshold (PRR = 2.0) as the **edge of a cliff**.
If you walk off the edge (PRR $\ge$ 2.0), you are in a "Signal" state.
The goal of the ML model is to warn you *before* you fall.

### **`distance_from_threshold`**
*   **Analogy**: How many meters are you from the edge?
*   **Math**: $2.0 - \text{Current PRR}$
*   **Why it matters**:
    *   If your PRR is 0.5, you are **1.5 units away** (Safe, far field).
    *   If your PRR is 1.9, you are **0.1 units away** (Dangerously close).
    *   The model learns that small distances = High Probability of crossing next quarter.

### **`quarters_to_threshold`**
*   **Analogy**: At your current walking speed, **when** will you fall off?
*   **Math**: $\frac{\text{Distance to Edge}}{\text{Current Velocity}}$
*   **Example**:
    *   You are at PRR 1.5 (Distance = 0.5).
    *   You are growing by +0.25 per quarter (Velocity).
    *   Result: $0.5 / 0.25 = \textbf{2 quarters}$ left until signal.
*   **Why it matters**: It converts abstract numbers into a time-based warning. "You have 2 quarters to act."

---

## **2. Pattern Features (The "Momentum")**
Patterns look at the **shape** of your journey. Is this a random spike, or a sustained march toward danger?

### **`consecutive_increases`**
*   **Analogy**: Winning Streak.
*   **What it measures**: How many quarters in a row has the risk gone UP?
*   **Scenario A**: PRR goes 1.0 $\rightarrow$ 0.9 $\rightarrow$ 1.1 $\rightarrow$ 0.8. (Streak = 0). Likely noise.
*   **Scenario B**: PRR goes 1.0 $\rightarrow$ 1.2 $\rightarrow$ 1.4 $\rightarrow$ 1.6. (Streak = 3).
*   **Why it matters**: A streak of 3+ increases is rarely an accident. It suggests a biological reality (like a bad drug batch or increasing awareness) is driving the numbers up.

### **`approaching_with_momentum`**
*   **Analogy**: A runaway truck.
*   **Logic**: High PRR + High Speed + Not Braking (Accel $\ge$ 0).
*   **Why it matters**:
    *   If a PRR is high (1.8) but **slowing down** (acceleration is negative), we might be safe. The truck is braking.
    *   If a PRR is high (1.8) and **speeding up** (acceleration is positive), we are definitely going to crash (cross the threshold) next quarter.

---

## **3. Context Features (The "Reputation")**
These features zoom out. They don't look at *just* the current specific problem (e.g., Pneumonitis); they look at the **drug itself**.

### **`other_ae_signals_same_quarter`**
*   **Analogy**: "Guilt by Association" or "Smoke and Fire".
*   **Question**: Is this drug causing *other* problems right now?
*   **Example**:
    *   We are analyzing **Pembrolizumab + Colitis**. The PRR is normal (1.0).
    *   *However*, Pembrolizumab is currently flagging signals for **Pneumonitis** AND **Hepatitis** in this same quarter.
*   **Why it matters**: If a drug is triggering alarms elsewhere in the body, it implies something is systematically wrong (e.g., the drug is very potent vs. immune system). The ML model learns that "Noisy drugs" are more likely to eventually trigger "Colitis" signals too, even if they haven't yet.

### **`drug_signal_history`**
*   **Analogy**: Criminal Record.
*   **Question**: Has this drug been a "bad actor" in the past year?
*   **Why it matters**: A drug that had 5 safety signals last year is historically distinct from a clean drug. The model uses this "reputation" to lower the bar for flagging new warnings; it trusts the clean drug more than the "noisy" one.
