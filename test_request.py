import requests

# The address of our robot friend (the API)
url = "http://localhost:8000/predict"

# The email we want to check
email_to_check = {
    "text": "Congratulations! You have won a lottery. Click here to claim your prize."
}

# Ask the robot
response = requests.post(url, json=email_to_check)

# See what the robot says
print("Robot says:", response.json())
