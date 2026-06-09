import pandas as pd
import numpy as np
import gradio as gr
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Load the customer activity data
try:
    df = pd.read_csv('customer_data.csv')
except FileNotFoundError:
    print("✗ Error: 'customer_data.csv' not found.")
    exit()

# 2. Split Features and Target
X = df[['days_since_last_login', 'support_tickets', 'monthly_spend']]
y = df['churn']

# Train an advanced Ensemble Model (Random Forest)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 3. Create the Risk Assessment Prediction Function
def assess_churn_risk(login_days, tickets, spend):
    # Format the input data for the model
    user_data = np.array([[login_days, tickets, spend]])
    
    # Get the raw probability of churning (class 1)
    churn_probability = model.predict_proba(user_data)[0][1] * 100
    
    # Generate custom warning levels based on data risk
    if churn_probability < 30:
        status = "✅ Low Risk (Healthy Customer)"
    elif churn_probability < 70:
        status = "⚠️ Medium Risk (Needs Attention)"
    else:
        status = "🚨 High Risk (Likely to Cancel!)"
        
    return f"Risk Level: {status}\nProbability of Churn: {churn_probability:.1f}%"

# 4. Build the Gradio UI Layout
interface = gr.Interface(
    fn=assess_churn_risk,
    inputs=[
        gr.Slider(minimum=0, maximum=30, value=5, step=1, label="Days Since Last Login"),
        gr.Slider(minimum=0, maximum=10, value=1, step=1, label="Support Tickets Raised This Month"),
        gr.Slider(minimum=100, maximum=5000, value=1500, step=100, label="Monthly Subscription Spend (₹)")
    ],
    outputs=gr.Textbox(label="AI Risk Assessment Report"),
    title="🛡️ Startup Customer Churn Predictor AI with soham",
    description="Analyze user engagement metrics to predict churn probability and flag high-risk accounts instantly."
)

# 5. Launch with live sharing active!
if __name__ == "__main__":
    interface.launch(inbrowser=True, share=True)