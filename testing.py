import requests
import json

url = "https://afr31tt4z9.execute-api.us-east-1.amazonaws.com/prod/predict"

# Test abstract
abstract = """
We study the quantum entanglement of photon pairs generated through 
spontaneous parametric down-conversion. Our experimental results show 
strong violation of Bell inequalities, confirming quantum non-locality.
"""

response = requests.post(
    url,
    json={"text": abstract},
    headers={"Content-Type": "application/json"}
)


result = response.json()

body_dict = json.loads(result["body"])

confidence = body_dict["confidence"]
predicted_category = body_dict["predicted_category"]

print(f"Category: {predicted_category}")
print(f"Confidence: {confidence}")
# for cat, prob in result['all_probabilities'].items():
#     print(f"  {cat}: {prob:.2%}")