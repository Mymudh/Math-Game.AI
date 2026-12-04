import pandas as pd
import random
import time
import os
import shutil
import sys
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
results = []
def clear():
    os.system('cls' if os.name == 'nt' else 'clear')
def center(text):
    return text.center(shutil.get_terminal_size().columns)
def animated_title():
    text = "🧠 MATH INTELLIGENCE GAME"
    for i in range(1, len(text) + 1):
        print(center(text[:i]), end="\r")
        time.sleep(0.02)
    print("\n")
def home():
    clear()
    animated_title()
    print(center("╔══════════════════════════════════════╗"))
    print(center("║   🎮 WELCOME TO MATH ARENA 🎮       ║"))
    print(center("╠══════════════════════════════════════╣"))
    print(center("║        1️⃣  Start Game              ║"))
    print(center("║        2️⃣  Instructions            ║"))
    print(center("║        3️⃣  Exit                    ║"))
    print(center("╚══════════════════════════════════════╝"))
    return input(center("👉 Select option (1/2/3): "))
def instructions():
    clear()
    print("\n📜 HOW TO PLAY")
    print("✔ Solve math questions")
    print("✔ Every 3 correct → level up")
    print("✔ You have 3 lives")
    print("✔ Type 'exit' anytime\n")
    input("Press Enter...")
def progress_animation():
    for i in range(20):
        sys.stdout.write("\r🎮 Processing: " + "█" * i)
        sys.stdout.flush()
        time.sleep(0.05)
    print("\n")
def generate_question(level):
    max_num = [10, 50, 100][level - 1]
    num1 = random.randint(1, max_num)
    num2 = random.randint(1, max_num)
    op = random.choice(['+', '-', '*', '/'])
    if op == '/':
        num1 = num1 * num2
    if op == '+':
        ans = num1 + num2
    elif op == '-':
        num1, num2 = max(num1, num2), min(num1, num2)
        ans = num1 - num2
    elif op == '*':
        ans = num1 * num2
    else:
        ans = num1 // num2
    return f"{num1} {op} {num2}", ans
def play_game():
    level = int(input("Select Level (1-Easy,2-Medium,3-Hard): "))
    score = 0
    lives = 3
    while lives > 0:
        clear()
        print(f"Level: {level} | Score: {score} | Lives: {lives}")
        q, correct = generate_question(level)
        user = input(f"{q} = ")
        if user.lower() == "exit":
            break
        if not user.lstrip('-').isdigit():
            continue
        user = int(user)
        results.append({
            "level": level,
            "user_answer": user,
            "correct_answer": correct,
            "is_correct": int(user == correct)
        })
        if user == correct:
            score += 1
        else:
            lives -= 1
        if score % 3 == 0 and level < 3:
            level += 1
    analyze_data()
def analyze_data():
    df = pd.DataFrame(results)
    if len(df) == 0:
        return
    print("\n📊 Data:\n", df)
    acc = df['is_correct'].mean()
    print(f"\n🎯 Final Accuracy: {acc:.2f}")
    progress_animation()
    df['is_correct'].value_counts().plot(kind='bar', color=['blue','lightpink'])
    plt.title("Correct vs Wrong")
    plt.show()
    df.groupby('level')['is_correct'].mean().plot(marker='o')
    plt.title("Accuracy by Level")
    plt.show()
    show_3d(df)
    run_ml(df)
    run_iris()
def show_3d(df):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(df['level'], df['user_answer'], df['is_correct'])

    ax.set_xlabel('Level')
    ax.set_ylabel('Answer')
    ax.set_zlabel('Correct')

    plt.title("3D Performance")
    plt.show()
def run_ml(df):
    if len(df) < 5:
        print("Not enough data for ML")
        return

    X = df[['level','user_answer']]
    y = df['is_correct']

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3)

    model = LogisticRegression()
    model.fit(X_train,y_train)

    pred = model.predict(X_test)
    print(f"🤖 ML Accuracy: {accuracy_score(y_test,pred):.2f}")

def run_iris():
    print("\n🌸 Iris Dataset Model")

    data = load_iris()
    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3)

    model = RandomForestClassifier()
    model.fit(X_train,y_train)

    pred = model.predict(X_test)
    print(f"🌸 Iris Accuracy: {accuracy_score(y_test,pred):.2f}")
def main():
    while True:
        c = home()

        if c == '1':
            play_game()
        elif c == '2':
            instructions()
        else:
            break
if __name__ == "__main__":
    main()