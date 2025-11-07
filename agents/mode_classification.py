import pandas as pd

# Create ground truth test set
test_cases = [
    {"query": "What is X?", "expected_mode": "naive"},
    {"query": "How do A, B, and C interact to produce D?", "expected_mode": "hybrid"},
    {"query": "Show me all entities related to Y", "expected_mode": "mix"},
    # Add 30-50 test cases
]

# Test classification
from agents import UserQueryAgent
agent = UserQueryAgent()

results = []
for case in test_cases:
    params = agent.analyze_query(case['query'])
    predicted_mode = params['mode']
    correct = predicted_mode == case['expected_mode']
    
    results.append({
        'query': case['query'],
        'expected': case['expected_mode'],
        'predicted': predicted_mode,
        'correct': correct
    })

df = pd.DataFrame(results)
accuracy = df['correct'].mean()

print(f"Mode Classification Accuracy: {accuracy:.2%}")
print(f"\nExpected range: 78-85%")
print(f"Your result: {'✓ Within expected range' if 0.78 <= accuracy <= 0.85 else '✗ Outside expected range'}")

# Confusion matrix
confusion = pd.crosstab(df['expected'], df['predicted'], 
                        rownames=['Actual'], colnames=['Predicted'])
print("\nConfusion Matrix:")
print(confusion)

