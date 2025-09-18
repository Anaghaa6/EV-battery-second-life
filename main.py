import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import pandas as pd
import io, base64

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from flask import Flask, render_template_string, request

app = Flask(__name__)


df = pd.read_csv("second_life_battery_dataset.csv")


X = df[['initial_capacity_kWh', 'battery_age_years']]
y = df['state_of_health_percent']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"✅ Random Forest trained. MAE on test set: {mae:.2f}%")


def estimate_runtime(remaining_capacity, load_watts):
    load_kw = load_watts / 1000.0
    if load_kw == 0:
        return float("inf")
    return remaining_capacity / load_kw

def recommend_use(capacity):
    if capacity >= 30:
        return "✅ Suitable for home backup or EV charging station"
    elif capacity >= 15:
        return "☀️ Good for solar storage or partial home backup"
    else:
        return "💡 Small appliances or light loads only"

def create_soh_plot(initial_capacity, years, soh):
    x = [0, int(years)]
    y = [100, soh]
    plt.figure(figsize=(6,4))
    plt.plot(x, y, marker="o", color="#009688")
    plt.title("Battery SOH Over Time")
    plt.xlabel("Years")
    plt.ylabel("SOH (%)")
    plt.grid()
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    img_data = base64.b64encode(buf.read()).decode("utf-8")
    plt.close()
    return img_data


HTML_TEMPLATE = """
<!doctype html>
<html>
<head>
    <title>EV Second Life Battery</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css">
    <style>
        body {
            font-family: Arial, sans-serif;
            background: #e0f2f1; /* light teal background */
            margin: 0;
            padding: 0;
            color: #333;
        }
        /* Header */
        header {
            background-color: #009688; /* teal */
            color: #fff;
            padding: 20px 40px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            position: sticky;
            top: 0;
            z-index: 10;
            box-shadow: 0 2px 6px rgba(0,0,0,0.2);
        }
        header h1 {
            margin: 0;
            font-size: 38px; /* Bigger title */
            font-weight: bold;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        header .emoji {
            font-size: 48px; /* Bigger emoji */
        }
        /* Navigation Bar */
        nav {
            display: flex;
            justify-content: flex-end; /* Shift right */
            gap: 40px;
        }
        nav a {
            color: #fff;
            text-decoration: none;
            font-size: 16px;
            display: flex;
            align-items: center;
            gap: 5px;
            transition: 0.3s;
            font-weight: bold;
        }
        nav a:hover {
            color: #c8fff4;
        }
        /* Container */
        .container {
            max-width: 900px;
            margin: 30px auto;
            background: #ffffff;
            padding: 30px;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }
        h2, h3 {
            text-align: center;
            color: #00796b; /* darker teal */
        }
        form {
            display: flex;
            flex-direction: column;
            gap: 15px;
            margin-bottom: 20px;
        }
        label {
            font-weight: bold;
        }
        input[type=number] {
            padding: 10px;
            border: 1px solid #ccc;
            border-radius: 6px;
            width: 100%;
        }
        input[type=submit] {
            background-color: #009688;
            color: white;
            padding: 12px;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 16px;
            transition: 0.3s;
        }
        input[type=submit]:hover {
            background-color: #00796b;
        }
        .result, .scenarios {
            background-color: #e0f7f5;
            padding: 20px;
            border-radius: 10px;
            margin-top: 20px;
            border: 1px solid #b2dfdb;
        }
        img {
            display: block;
            margin: 20px auto;
            border: 2px solid #ddd;
            border-radius: 10px;
            max-width: 100%;
        }
        /* Feedback Section */
        #feedback {
            background-color: #009688;
            color: #fff;
            padding: 40px 20px;
            text-align: center;
        }
        #feedback h3 {
            margin-top: 0;
            color: #fff;
        }
        #feedback textarea {
            width: 60%;
            height: 100px;
            border-radius: 6px;
            padding: 10px;
            border: 1px solid #ccc;
            margin-bottom: 10px;
        }
        #feedback button {
            background-color: #00796b;
            color: white;
            border: none;
            padding: 10px 20px;
            border-radius: 6px;
            cursor: pointer;
            font-weight: bold;
        }
        #feedback button:hover {
            background-color: #004d40;
        }

        /* Contact Section */
        #contact {
            background-color: #e0f7f5;
            color: #333;
            padding: 40px 20px;
            text-align: center;
        }
        #contact h3 {
            margin-top: 0;
            color: #00796b;
        }
        #contact p {
            font-size: 18px;
            margin: 5px 0;
        }

        footer {
            text-align: center;
            padding: 15px;
            color: #fff;
            background-color: #00796b;
        }
        /* Intro text */
        .intro {
            text-align: center;
            font-size: 18px;
            color: #555;
            margin-bottom: 30px;
        }
    </style>
</head>
<body>
    <header>
        <h1><span class="emoji">🛵</span> EV Second Life Battery</h1>
        <nav>
            <a href="#"><i class="fas fa-home"></i> Home</a>
            <a href="#feedback"><i class="fas fa-comment-dots"></i> Feedback</a>
            <a href="#contact"><i class="fas fa-phone-alt"></i> Contact</a>
        </nav>
    </header>
    <div class="container">
        <div class="intro">
            <p>This project uses a machine learning model to estimate the remaining capacity and State of Health (SOH) of second-life batteries based on their initial capacity and years of usage. It also recommends possible re-use scenarios to promote sustainability and energy efficiency.</p>
        </div>

        <form method="post">
            <label>Enter Battery Index (0 to {{ max_index }}):</label>
            <input type="number" name="index" min="0" max="{{ max_index }}" required>
            
            <label>Load (Watts):</label>
            <input type="number" name="load" required>
            
            <input type="submit" value="Run Simulation">
        </form>

        {% if result %}
        <div class="result">
            <h2>Results for Battery #{{ index }}</h2>
            <p>{{ result|safe }}</p>
        </div>

        <div class="scenarios">
            <h3>Real-Life Scenarios:</h3>
            <p>{{ scenarios|safe }}</p>
        </div>

        <div class="plot">
            <h3>SOH Prediction:</h3>
            <img src="data:image/png;base64,{{ plot }}" alt="SOH plot">
        </div>
        {% endif %}
    </div>

    <!-- Feedback Section -->
    <div id="feedback">
        <h3>We value your feedback</h3>
        <p>Share your thoughts about the Second Life Battery Project:</p>
        <textarea placeholder="Type your feedback here..."></textarea><br>
        <button>Submit Feedback</button>
    </div>

    <!-- Contact Section -->
    <div id="contact">
        <h3>Contact Us</h3>
        <p><strong>Email:</strong> evbattery@example.com</p>
        <p><strong>Phone:</strong> +91 98765 43210</p>
        <p>We’re happy to hear from you. Reach out for collaborations or feedback!</p>
    </div>

    <footer>
        © 2025 EV Second Life Battery – Powered by Flask & Random Forest
    </footer>
</body>
</html>
"""



@app.route("/", methods=["GET", "POST"])
def index():
    result, scenarios, plot = "", "", ""
    battery_index = None

    if request.method == "POST":
        try:
            battery_index = int(request.form["index"])
            load = float(request.form["load"])

            
            row = df.iloc[battery_index]

            
            predicted_soh = model.predict([[row["initial_capacity_kWh"], row["battery_age_years"]]])[0]
            remaining = row["initial_capacity_kWh"] * (predicted_soh / 100)
            runtime = estimate_runtime(remaining, load)
            usage = recommend_use(remaining)

            
            result = f"After {row['battery_age_years']} years: Predicted SOH = {predicted_soh:.1f}% | Capacity = {remaining:.2f} kWh<br>"
            result += f"Runtime: ~{runtime:.1f} hours at {load} W<br>"
            result += f"Recommendation: {usage}"

            
            scooters = int(remaining / 2)
            scenarios = f"""
            🏠 Home Backup: Battery = {remaining:.2f} kWh, Load = {load/1000:.2f} kW → Runtime = {runtime:.1f} hours<br>
            ☀️ Solar Storage: Use battery at night after daytime solar charging.<br>
            ⚡ EV Charging: Fully charge about {scooters} scooters (2 kWh each).
            """

            
            plot = create_soh_plot(row["initial_capacity_kWh"], row["battery_age_years"], predicted_soh)

        except Exception as e:
            result = f"Error: {str(e)}"

    return render_template_string(HTML_TEMPLATE,
                                result=result,
                                scenarios=scenarios,
                                plot=plot,
                                max_index=len(df)-1,
                                index=battery_index)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
