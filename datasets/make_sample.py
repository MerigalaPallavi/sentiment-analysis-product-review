# Generates a SYNTHETIC test dataset (template sentences) - NOT real customer data.
import random, csv
random.seed(1)
P = ["Wireless Earbuds", "Coffee Maker", "Yoga Mat", "Laptop Stand", "Water Bottle", "Desk Lamp"]
pos = ["Excellent quality, I love it", "Great value and works perfectly", "Amazing product, highly recommended", "Very happy, fantastic and durable"]
neg = ["Terrible, broke after a week", "Poor quality and a waste of money", "Awful experience, very disappointed", "Bad design, cheap and useless"]
neu = ["It arrived on Tuesday", "Package contains the item and a manual", "Standard size as listed"]
rows = []
for i in range(300):
    k = random.choice(["p", "n", "u"]); t = random.choice({"p": pos, "n": neg, "u": neu}[k])
    r = {"p": random.choice([4, 5]), "n": random.choice([1, 2]), "u": 3}[k]
    p = random.randrange(len(P))
    rows.append([f"P{p+1}", P[p], f"C{random.randrange(200)}", t, r, f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}"])
rows += rows[:5]  # a few exact duplicates to demo de-duplication
w = csv.writer(open("sample_reviews.csv", "w", newline="", encoding="utf-8"))
w.writerow(["Product_ID", "Product_Name", "Customer_ID", "Review_Text", "Rating", "Review_Date"]); w.writerows(rows)
