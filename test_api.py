import sys
sys.path.insert(0, '.')
import urllib.request
import json

print("\n" + "="*70)
print("TESTING FINAL MODEL ON API")
print("="*70 + "\n")

test_samples = [
    ("Verify your identity Click here now", "SPAM"),
    ("Meeting scheduled for tomorrow at 3 PM", "HAM"),
    ("Claim your free prize worth $1000", "SPAM"),
    ("Thanks for your email, I will review it", "HAM"),
    ("Update your password immediately", "SPAM"),
    ("The project report is attached", "HAM"),
    ("Congratulations you won the lottery", "SPAM"),
    ("See you at the conference next week", "HAM"),
]

correct = 0
for text, expected in test_samples:
    body = json.dumps({'text': text})
    req = urllib.request.Request(
        'http://127.0.0.1:8000/predict',
        data=body.encode(),
        headers={'Content-Type': 'application/json'}
    )
    
    try:
        response = urllib.request.urlopen(req).read().decode()
        result = json.loads(response)
        
        is_spam = result['is_spam']
        confidence = result['confidence']
        pred_label = "SPAM" if is_spam else "HAM"
        
        match = "✓" if (is_spam and expected == "SPAM") or (not is_spam and expected == "HAM") else "✗"
        if match == "✓":
            correct += 1
        
        print(f"{match} {pred_label:4s} ({confidence*100:5.1f}%) | Expected: {expected:4s} | {text[:45]}...")
    except Exception as e:
        print(f"✗ ERROR: {str(e)[:50]}")

print("\n" + "="*70)
print(f"ACCURACY ON TEST SET: {correct}/{len(test_samples)} ({correct/len(test_samples)*100:.1f}%)")
print("="*70 + "\n")
