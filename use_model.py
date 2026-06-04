import joblib

model_name = "nepali_emotion_model.pkl"

try: 
    model = joblib.load(model_name)
except FileNotFoundError:
    print(f"could not find {model_name}, first train model")
    exit()

sentancte = "kasto cha timi lai"

predic = model.predict([sentancte])

print(f"Sentence: '{sentancte}'")
print(f"Predicted Emotion: -> **{predic}**")

print("Live Interface (Type 'exit' to stop):")
while True:
    user_input = input("Enter Nepali text: ").strip()
    if user_input.lower() in ['exit', 'quit']:
        break
    if not user_input:
        continue
        
    live_prediction = model.predict([user_input])[0]
    print(f"Detected Emotion: -> {live_prediction}\n")