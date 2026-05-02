### Multi-Agent AI Decision Support System

---

## ## Task 1: Problem Definition
The following scenarios represent real-life conflicts where multi-dimensional reasoning is required to move past emotional reactions toward a strategic resolution.

### Scenario 1: The Overextended Student
*   **The Story**: A junior student taking 18 credits and leading two clubs explodes at a professor over a "C" grade.
*   **The Decision Problem**: How to repair a professional relationship damaged by an emotional outburst while addressing the root cause of systemic burnout[cite: 2].

### Scenario 2: The Ambitious Partner
*   **The Story**: An aspiring entrepreneur misses a 5-year anniversary dinner due to startup work, leading to an ultimatum from their partner.
*   **The Decision Problem**: Navigating the conflict between personal ambition and relational commitment without sacrificing either entirely[cite: 2].

---

## ## Task 2: Agent Design (Book-Based Lenses)
Each agent in this system is designed with a specific persona and reasoning style based on established psychological and philosophical frameworks.

| Agent Name | Book & Author | Persona | Reasoning Style |
| :--- | :--- | :--- | :--- |
| **The Essentialist** | *Essentialism* by Greg McKeown | **The Clarity Filter** | Focuses on ruthlessly eliminating non-essential tasks to reclaim time for the "vital few"[cite: 2]. |
| **The Shadow Analyst** | *The Laws of Human Nature* by Robert Greene | **The Psychological Realist** | Analyzes hidden motives, ego, and power dynamics beneath surface-level behavior[cite: 2]. |
| **The Antifragility Engineer** | *Antifragile* by Nassim Nicholas Taleb | **The Chaos Engineer** | Seeks to restructure systems so that shocks and stress actually result in growth and strength[cite: 2]. |
| **The Synthesizer** | **Master Orchestrator** | **The Chief Advisor** | Integrates specialized outputs into a balanced, actionable 3-step plan[cite: 2]. |

---

## ## Task 3: Multi-Agent Pipeline Architecture
### **Architecture Choice: Sequential Pipeline → Synthesizer**
The system follows a **Sequential Workflow**. The user scenario is passed to the three specialist agents independently. Their individual outputs are then aggregated and passed to the **Synthesizer Agent**[cite: 2].

### **Justification**
*   **Diversity of Thought**: Running the specialist agents independently prevents "groupthink," ensuring each book's philosophy remains pure[cite: 2].
*   **Conflict Resolution**: The Synthesizer acts as a meta-layer to resolve contradictory advice (e.g., *Antifragile* suggesting more stress vs. *Essentialism* suggesting less activity) into a practical middle ground[cite: 2].

---

## ## Code Implementation

```python
# =====================================================================
# SECTION 1: SETUP & CLIENT INITIALIZATION
# =====================================================================
!pip install -q google-genai

from google import genai
from google.genai import types
from kaggle_secrets import UserSecretsClient

# Initialize Client
API_KEY = UserSecretsClient().get_secret("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY)
MODEL_ID = 'gemini-2.5-flash'

# =====================================================================
# SECTION 2: SYSTEM INSTRUCTIONS (TASK 2)
# =====================================================================
agent_instructions = {
    "Baseline": "You are a helpful AI assistant. Give general advice.",
    
    "Essentialism": """Persona: The Clarity Filter. Based on Greg McKeown's work. 
    Reasoning Style: Identify the 'vital few' vs 'trivial many'. 
    Advise ruthlessly eliminating non-essentials to reclaim time.""",
    
    "Human Nature": """Persona: The Psychological Realist. Based on Robert Greene's work. 
    Reasoning Style: Look past surface emotions to ego, insecurity, and power dynamics.""",
    
    "Antifragile": """Persona: The Chaos Engineer. Based on Nassim Taleb's work. 
    Reasoning Style: Identify how to benefit from disorder and remove hidden fragilities."""
}

# =====================================================================
# SECTION 3: PIPELINE EXECUTION (TASK 3)
# =====================================================================
def run_system(scenario_text):
    # 1. Baseline Run (Single Agent)
    baseline = client.models.generate_content(
        model=MODEL_ID, contents=scenario_text,
        config=types.GenerateContentConfig(system_instruction=agent_instructions["Baseline"])
    )
    
    # 2. Multi-Agent Specialist Runs
    agent_outputs = {}
    for agent in ["Essentialism", "Human Nature", "Antifragile"]:
        response = client.models.generate_content(
            model=MODEL_ID, contents=scenario_text,
            config=types.GenerateContentConfig(system_instruction=agent_instructions[agent])
        )
        agent_outputs[agent] = response.text

    # 3. Orchestrator Synthesis
    synthesis_prompt = f"Original Scenario: {scenario_text}\n\n" + \
                       "\n".join([f"{k} Advice: {v}" for k, v in agent_outputs.items()])
    
    final_plan = client.models.generate_content(
        model=MODEL_ID, contents=synthesis_prompt,
        config=types.GenerateContentConfig(system_instruction="You are the Master Orchestrator. Provide a 3-step plan.")
    )
    
    return baseline.text, agent_outputs, final_plan.text

# Example run for Scenario 1
scenario = "I yelled at my professor after getting a C due to burnout from 18 credits and club duties."
baseline, specialists, synthesis = run_system(scenario)
print(f"ORCHESTRATOR PLAN:\n{synthesis}")
```

---

## ## Task 4: Evaluation & Comparison
### **Single-Agent vs. Multi-Agent Effectiveness**
*   **Single-Agent (Baseline)**: Tends to provide standard, empathetic advice (e.g., "Take a deep breath," "Apologize") which is helpful but generic[cite: 2].
*   **Multi-Agent (Ours)**: Provides **divergent insights**. For example, the *Human Nature* agent identifies the "ego wound" of the professor, while the *Antifragile* agent views the burnout as a "stress signal" to be exploited for structural change[cite: 2].
