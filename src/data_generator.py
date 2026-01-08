import pandas as pd
import numpy as np

def generate_delivery_data(n_samples=10000):
    """
    Generates synthetic delivery data with non-linear traffic patterns.
    """
    np.random.seed(42)
    
    # 1. Basic Features
    distance_km = np.random.uniform(1, 20, n_samples)
    hour_of_day = np.random.randint(8, 24, n_samples) # 8 AM to Midnight
    vehicle_type = np.random.choice(['Bicycle', 'Motorcycle', 'Car'], n_samples)
    weather = np.random.choice(['Sunny', 'Rainy'], n_samples, p=[0.8, 0.2])
    
    # 2. Base Time Calculation (Minutes)
    # Avg speeds: Bike=15km/h, Moto=40km/h, Car=30km/h (city avg)
    speed_map = {'Bicycle': 15, 'Motorcycle': 40, 'Car': 30}
    base_speeds = np.array([speed_map[v] for v in vehicle_type])
    
    time_minutes = (distance_km / base_speeds) * 60
    
    # 3. Add "Rush Hour" Non-Linearity (The XGBoost Advantage)
    # Traffic spikes between 5 PM (17) and 7 PM (19)
    # Linearity fails here because it can't model a sudden "bump" in the middle of the day.
    is_rush_hour = (hour_of_day >= 17) & (hour_of_day <= 19)
    time_minutes[is_rush_hour] *= 1.5  # 50% slower during rush hour
    
    # 4. Add "Weather Interaction" (The Tree Advantage)
    # Rain slows Motorcycles (-20%) and Bicycles (-30%) significantly, but Cars less (-10%)
    for i in range(n_samples):
        if weather[i] == 'Rainy':
            if vehicle_type[i] == 'Motorcycle':
                time_minutes[i] *= 1.4
            elif vehicle_type[i] == 'Bicycle':
                time_minutes[i] *= 1.5
            else: # Car
                time_minutes[i] *= 1.2

    # Add random noise
    time_minutes += np.random.normal(0, 3, n_samples)
    time_minutes = np.maximum(time_minutes, 5) # Minimum 5 mins
    
    df = pd.DataFrame({
        'Distance_km': distance_km,
        'Hour': hour_of_day,
        'Vehicle': vehicle_type,
        'Weather': weather,
        'Delivery_Time_Min': time_minutes
    })
    
    return df