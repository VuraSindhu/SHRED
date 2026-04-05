import pandas as pd
import numpy as np
import os

def generate_data(num_samples=1000):
    """
    Generate a synthetic email dataset.
    """
    spam_subjects = [
        "Win a lottery!", "Claim your prize", "Urgent: Account Update", 
        "Cheap meds", "Free Bitcoin", "Hot singles in your area",
        "Congratulations you won", "Bank transfer request", "Verify your identity"
    ]
    
    ham_subjects = [
        "Meeting tomorrow", "Project update", "Lunch plans?", 
        "Family reunion", "Invoice attached", "Weekly report",
        "Happy birthday", "Question about the code", "Vacation photos"
    ]
    
    data = []
    for _ in range(num_samples):
        is_spam = np.random.choice([0, 1])
        if is_spam:
            subject = np.random.choice(spam_subjects)
            body = f"{subject} Click here to {subject.lower()} now! Limited time offer."
        else:
            subject = np.random.choice(ham_subjects)
            body = f"Hi, regarding the {subject.lower()}. Let me know what you think. Thanks."
            
        data.append({'text': body, 'label': is_spam})
        
    df = pd.DataFrame(data)
    
    output_dir = 'data/raw'
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'email_dataset.csv')
    
    df.to_csv(output_path, index=False)
    print(f"Generated {num_samples} samples at {output_path}")

if __name__ == "__main__":
    generate_data()
