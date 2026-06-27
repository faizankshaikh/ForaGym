import warnings
warnings.filterwarnings('ignore')
import sys
import os
sys.path.append(os.path.abspath('..'))

import gymnasium as gym

def obs_to_text(obs):
    days = obs['days_left']
    life = obs['life_points']
    fields = obs['field_state']
    active_fields = sum(fields)
    weather = "Rainy" if obs['weather_type'] == 1 else "Clear"
    
    text = (
        f"State: {days} days left to survive. "
        f"Your current life points are {life}. "
        f"There are {active_fields} active fields out of {len(fields)}. "
        f"The weather is {weather}."
    )
    return text

def main():
    env = gym.make("foragym:foragym/ForaGym-v0")
    obs, info = env.reset()
    
    print("Welcome to ForaGym (Simple Environment)!")
    print("You need to survive for 5 days.")
    print("Each turn you can choose to 'Wait' (action 0) or 'Forage' (action 1).")
    print("Waiting costs 1 life point. Foraging has a chance to succeed or fail based on fields and weather.")
    print("If you run out of life points, you lose.")
    print("---------------------------------------------------------")
    
    done = False
    turn_count = 1
    
    while not done:
        print(f"\n--- Turn {turn_count} ---")
        print(obs_to_text(obs))
        print("\nWhat action do you want to take? (0: Wait, 1: Forage)")
        
        while True:
            try:
                action_str = input("> ")
                action = int(action_str.strip())
                if action in [0, 1]:
                    break
                else:
                    print("Invalid input. Please enter 0 or 1.")
            except ValueError:
                print("Invalid input. Please enter 0 or 1.")
                
        action_name = "Wait" if action == 0 else "Forage"
        print(f"\nYou decided to: {action_name}.")
        
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # Analyze outcome in plain english
        life_diff = next_obs['life_points'] - obs['life_points']
        
        if action == 0:
            print("Outcome: You waited and naturally consumed 1 life point.")
        else:
            if life_diff > 0:
                print("Outcome: You foraged successfully and found food! You gained 1 life point.")
            elif life_diff < 0:
                print(f"Outcome: You failed to forage safely. You lost {-life_diff} life points.")
            else:
                print("Outcome: You foraged, but life points remained unchanged.")
                
        if reward < 0:
            print("\nResult: You ran out of life points and died. Game over!")
        elif done and reward == 0:
            print("\nResult: Congratulations! You survived the required days.")
            
        obs = next_obs
        turn_count += 1
        
    print("Session ended.")

if __name__ == "__main__":
    main()
