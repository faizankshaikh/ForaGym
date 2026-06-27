import warnings
warnings.filterwarnings('ignore')
import sys
import os
import json
import urllib.request
import re

sys.path.append(os.path.abspath('..'))
import gymnasium as gym

def obs_to_text(obs):
    days = obs['days_left']
    life = obs['life_points']
    fields = obs['field_state']
    active_fields = sum(fields)
    weather = "Rainy" if obs['weather_type'] == 1 else "Clear"
    
    return (
        f"State: {days} days left to survive. "
        f"Your current life points are {life}. "
        f"There are {active_fields} active fields out of {len(fields)}. "
        f"The weather is {weather}."
    )

def ask_llm(prompt, model="nemotron-3-super:cloud", response_format=None):
    url = "http://localhost:11434/api/generate"
    data = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    
    if response_format:
        data["format"] = response_format
        
    req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result.get("response", "")
    except Exception as e:
        print(f"Error communicating with Ollama: {e}")
        return None

def main():
    log_file = open("scripts/llm_play_log.txt", "w", encoding="utf-8")
    def log_print(*args, **kwargs):
        text = " ".join(str(a) for a in args)
        print(text.encode('ascii', 'replace').decode('ascii'), **kwargs)
        print(*args, file=log_file, **kwargs)
        log_file.flush()

    env = gym.make("foragym:foragym/ForaGym-v0")
    model_name = "nemotron-3-super:cloud"
    
    log_print(f"Welcome to ForaGym! Let's watch the LLM ({model_name}) play 5 episodes.")
    log_print("---------------------------------------------------------")
    
    system_prompt = (
        "You are playing a survival game. You start with a certain number of life points (maximum 4). "
        "Your win condition is to survive until the 'days left' reaches 0 without your life points dropping to 0.\n"
        "Each turn you can choose to 'Wait' (action 0) or 'Forage' (action 1).\n"
        "- Wait (action 0): Safely consumes exactly 1 life point.\n"
        "- Forage (action 1): You attempt to find food. A successful forage grants you +1 life point (capped at 4). A failed forage costs you 2 life points due to danger or exhaustion.\n"
        "Your chance of foraging success increases with the number of active fields, and decreases slightly if the weather is Rainy."
    )
    
    schema = {
        "type": "object",
        "properties": {
            "reasoning": {
                "type": "string",
                "description": "Explain your thought process for choosing the action."
            },
            "action": {
                "type": "integer",
                "enum": [0, 1],
                "description": "0 to Wait, 1 to Forage"
            }
        },
        "required": ["reasoning", "action"]
    }
    
    for episode in range(1, 6):
        obs, info = env.reset()
        done = False
        turn_count = 1
        turn_history = []
        log_print(f"\n================ Episode {episode} ================")
        
        while not done:
            log_print(f"\n--- Turn {turn_count} ---")
            state_text = obs_to_text(obs)
            log_print(state_text)
            
            history_text = "Turn History:\n" + "\n".join(turn_history) if turn_history else "Turn History: None (First turn)"
            
            prompt = system_prompt + f"\n\n{history_text}\n\nCurrent {state_text}\nWhat action do you want to take?"
            
            log_print(f"\n--- PROMPT TO LLM ---\n{prompt}\n---------------------")
            log_print(f"\nAsking {model_name}...")
            response = ask_llm(prompt, model_name, response_format=schema)
            
            if response is None:
                log_print("Failed to get response, terminating.")
                break
                
            log_print(f"\n--- RAW LLM RESPONSE ---\n{response}\n------------------------")
                
            try:
                parsed_response = json.loads(response)
                if isinstance(parsed_response, dict):
                    action = parsed_response.get("action", 0)
                    reasoning = parsed_response.get("reasoning", "No reasoning provided.")
                else:
                    action = 0
                    reasoning = f"Parsing error: LLM returned non-object ({type(parsed_response).__name__})"
                if action not in [0, 1]:
                    action = 0
            except json.JSONDecodeError:
                log_print(f"Failed to parse JSON response: {response}")
                action = 0
                reasoning = "Parsing error"
                
            log_print(f"LLM Reasoning: {reasoning}")
                
            action_name = "Wait" if action == 0 else "Forage"
            log_print(f"Decided action: {action_name} ({action})")
            
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            life_diff = next_obs['life_points'] - obs['life_points']
            
            if action == 0:
                outcome_str = "Waited and safely consumed 1 life point."
                log_print("Outcome: The LLM waited and naturally consumed 1 life point.")
            else:
                if life_diff > 0:
                    outcome_str = "Foraged successfully and gained 1 life point."
                    log_print("Outcome: The LLM foraged successfully and found food! Gained 1 life point.")
                elif life_diff < 0:
                    outcome_str = f"Failed to forage safely and lost {-life_diff} life points."
                    log_print(f"Outcome: The LLM failed to forage safely. Lost {-life_diff} life points.")
                else:
                    outcome_str = "Foraged but life points remained unchanged."
                    log_print("Outcome: The LLM foraged, but life points remained unchanged.")
                    
            turn_history.append(f"Turn {turn_count}: Action={action_name} -> {outcome_str}")
                    
            if reward < 0:
                log_print("\nResult: The LLM ran out of life points and died. Game over!")
            elif done and reward == 0:
                log_print("\nResult: The LLM survived! Congratulations.")
                
            obs = next_obs
            turn_count += 1
            
    log_print("\nAll sessions ended.")
    log_file.close()

if __name__ == "__main__":
    main()
