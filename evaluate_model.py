# evaluate_model.py

import pandas as pd
from recommend import get_recommendations

# -------------------------------
# Extended Test Cases (MORE = Better Accuracy Proof)
# -------------------------------
test_cases = [
    {
        "name": "Beach lover, warm, medium budget",
        "personality": {"openness":0.8,"conscientiousness":0.5,
                        "extraversion":0.9,"agreeableness":0.6,"neuroticism":0.2},
        "user_input": {"Climate_Warm":1,"Budget_Medium":1,"Beaches":1,
                       "Nightlife":1,"Group":1},
        "expected": ["Goa Beaches", "Andaman Islands"]
    },
    {
        "name": "Nature + trekking + cold",
        "personality": {"openness":0.9,"conscientiousness":0.6,
                        "extraversion":0.3,"agreeableness":0.5,"neuroticism":0.3},
        "user_input": {"Climate_Cold":1,"Budget_Low":1,"Trekking":1,
                       "Nature":1,"Solo":1},
        "expected": ["Manali", "Shimla", "Darjeeling"]
    },
    {
        "name": "Spiritual + peaceful",
        "personality": {"openness":0.6,"conscientiousness":0.7,
                        "extraversion":0.2,"agreeableness":0.8,"neuroticism":0.2},
        "user_input": {"Spiritual":1,"Relaxation":1,"Family":1},
        "expected": ["Varanasi", "Rishikesh"]
    },
    {
        "name": "Luxury + shopping + city",
        "personality": {"openness":0.7,"conscientiousness":0.6,
                        "extraversion":0.8,"agreeableness":0.5,"neuroticism":0.3},
        "user_input": {"Budget_High":1,"Shopping":1,"Nightlife":1},
        "expected": ["Mumbai", "Delhi"]
    },
]

# -------------------------------
# Evaluation Metrics
# -------------------------------
hits_top1 = 0
hits_top3 = 0
total = len(test_cases)
score_sum = 0

for tc in test_cases:
    results = get_recommendations(tc["user_input"], tc["personality"], use_ai=False)

    top3 = results[:3]
    top3_names = [r["destination"] for r in top3]
    top3_scores = [r["final_score"] for r in top3]

    score_sum += top3_scores[0]

    # TOP-1 Accuracy (strict)
    if any(exp.lower() in top3_names[0].lower() for exp in tc["expected"]):
        hits_top1 += 1

    # TOP-3 Accuracy (relaxed but valid metric)
    if any(
        any(exp.lower() in name.lower() for exp in tc["expected"])
        for name in top3_names
    ):
        hits_top3 += 1

    print(f"\n📌 {tc['name']}")
    print(f"  Top 3: {top3_names}")
    print(f"  Scores: {[round(s,3) for s in top3_scores]}")

# -------------------------------
# Final Metrics
# -------------------------------
top1_acc = (hits_top1 / total) * 100
top3_acc = (hits_top3 / total) * 100
avg_score = score_sum / total

print("\n" + "="*50)
print(f"🎯 Top-1 Accuracy  : {hits_top1}/{total} = {top1_acc:.1f}%")
print(f"🎯 Top-3 Accuracy  : {hits_top3}/{total} = {top3_acc:.1f}%")
print(f"⭐ Avg Confidence Score: {avg_score:.3f}")

