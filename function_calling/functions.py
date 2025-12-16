# functions.py
from datetime import datetime
import pytz
import random

def get_weather(location: str):
    conditions = ["sunny", "cloudy", "rainy", "stormy", "foggy"]
    temperature = random.randint(20, 35)
    return {"location": location, "condition": random.choice(conditions), "temperature": f"{temperature}°C"}

def get_time(timezone: str):
    try:
        now = datetime.now(pytz.timezone(timezone))
        return {"timezone": timezone, "time": now.strftime("%Y-%m-%d %H:%M:%S")}
    except Exception:
        return {"error": "Invalid timezone"}
