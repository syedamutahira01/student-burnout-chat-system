import pandas as pd
import random
from datetime import datetime, timedelta

def generate_longitudinal_dataset(num_records=80):
    courses = ["BS Computer Science", "MBBS Medicine", "BBA Finance", "BE Electrical Eng"]
    cities = ["Karachi", "Lahore", "Islamabad / Rawalpindi", "Peshawar", "Quetta", "Multan", "Faisalabad", "Khairpur / Sukkur"]
    students = [f"STU_{1000 + i}" for i in range(15)]
    
    sample_pool = [
        ("Everything is going smoothly with my studies!", "Low"),
        ("A bit tired from late night preparation, but managing fine.", "Low"),
        ("I feel overwhelmed with project deadlines coming up.", "Moderate"),
        ("I feel drowning in assignments and can't sleep properly anymore.", "High"),
        ("Feeling completely hopeless and burnt out.", "High"),
        ("I'm confused about my career and don't know what to do after graduation.", "Low"),
        ("My parents keep comparing me with my cousins and I feel the pressure.", "Low"),
        ("I'm going through a hard time and feel very alone since my breakup.", "Moderate"),
    ]
    
    data = []
    base_date = datetime.now() - timedelta(days=30)
    
    for i in range(num_records):
        student_id = random.choice(students)
        city = random.choice(cities)
        course = random.choice(courses)
        text, expected = random.choice(sample_pool)
        date = base_date + timedelta(days=random.randint(0, 30))
        
        data.append({
            "entry_id": f"E-{10000+i}",
            "student_id": student_id,
            "city": city,
            "course": course,
            "timestamp": date.strftime("%Y-%m-%d %H:%M"),
            "journal_entry": text
        })
        
    df = pd.DataFrame(data)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df.sort_values(by="timestamp", ascending=False).reset_index(drop=True)
