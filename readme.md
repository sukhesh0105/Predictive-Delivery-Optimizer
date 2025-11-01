# 🚛 Predictive Delivery Optimizer  
### AI-Powered Logistics Delay Prediction & Analytics Dashboard  

**Developed by:** Sukhesh E.  
**Tech Stack:** Python | Streamlit | Scikit-learn | Plotly | Pandas  

---

## 🎯 Project Overview
The **Predictive Delivery Optimizer** is an AI-driven web app that helps **NexGen Logistics** forecast delivery delays **before** they occur.  
It uses historical logistics data to identify high-risk orders and suggests corrective actions to boost on-time performance and reduce operational costs.

---

## 🧩 Problem Statement
NexGen Logistics faces:
- Frequent **delivery delays**  
- **Inefficient vehicle routing**  
- Rising **operational costs**  
- Declining **customer satisfaction**

**Solution:**  
Predict likely delays, analyze their causes, and visualize insights through an interactive dashboard that guides data-driven operational decisions.

---

## ⚙️ Features
- 🧮 **ML-based delay prediction** (Random Forest Classifier)  
- 📊 **Interactive dashboards** with KPIs & trends  
- 🧠 **Feature-importance insights** to reveal top delay drivers  
- 📤 **CSV upload/download** for new-order predictions  
- 💡 **Actionable recommendations** for carriers, routes & vehicles  

---

## 📂 Datasets Used
| Dataset | Description |
|----------|-------------|
| `orders.csv` | Order ID, date, segment, priority, category, value, origin, destination |
| `delivery_performance.csv` | Carrier, promised vs actual days, status, rating, cost |
| `routes_distance.csv` | Distance, fuel, toll charges, traffic delay, weather impact |
| `vehicle_fleet.csv` | Vehicle type, capacity, fuel efficiency, CO₂ emission |

---

## 🧠 Methodology
1. **Data Preprocessing**
   - Merge CSVs on `Order_ID`
   - Clean and standardize columns  
   - Derive `delay_hours` and `delayed` flag  
2. **Feature Engineering**
   - Encode categorical fields  
   - Compute cost/km, fuel use, traffic index  
3. **Model Building**
   - Train Random Forest Classifier to predict delayed vs on-time  
   - Evaluate accuracy & feature importance  
4. **Visualization**
   - Streamlit UI with tabs: Overview | Delay Prediction | Visual Analytics | Recommendations  
