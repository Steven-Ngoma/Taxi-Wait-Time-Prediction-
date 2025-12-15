# Focused Taxi Wait Time Analysis
# All visualizations centered on Wait_Time_Minutes

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=== FOCUSED TAXI WAIT TIME ANALYSIS ===")

# Load data
df = pd.read_csv('taxi_wait_times_50000.csv')
print(f"Dataset loaded: {df.shape[0]} records")

# Clean missing values
for col in df.columns:
    if df[col].dtype in ['int64', 'float64']:
        df[col].fillna(df[col].median(), inplace=True)
    else:
        df[col].fillna(df[col].mode()[0], inplace=True)

# Feature engineering for wait time analysis
df['hour'] = pd.to_datetime(df['Request_Time'], format='%H:%M').dt.hour
day_mapping = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3, 
               'Friday': 4, 'Saturday': 5, 'Sunday': 6}
df['day_num'] = df['Day_Of_Week'].map(day_mapping)
df['rush_hour'] = ((df['hour'].between(7, 9)) | (df['hour'].between(17, 19))).astype(int)
df['is_weekend'] = (df['day_num'] >= 5).astype(int)

print("\n=== TAXI WAIT TIME VISUALIZATIONS ===")

# Set style for professional plots
plt.style.use('default')
sns.set_palette("husl")

# 1. WAIT TIME DISTRIBUTION
plt.figure(figsize=(12, 6))
plt.hist(df['Wait_Time_Minutes'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
plt.axvline(df['Wait_Time_Minutes'].mean(), color='red', linestyle='--', linewidth=2, 
           label=f'Mean: {df["Wait_Time_Minutes"].mean():.1f} min')
plt.axvline(df['Wait_Time_Minutes'].median(), color='green', linestyle='--', linewidth=2, 
           label=f'Median: {df["Wait_Time_Minutes"].median():.1f} min')
plt.title('Distribution of Taxi Wait Times', fontsize=16, fontweight='bold')
plt.xlabel('Wait Time (minutes)', fontsize=12)
plt.ylabel('Number of Requests', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('1_wait_time_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. WAIT TIME BY PICKUP LOCATION
plt.figure(figsize=(12, 6))
location_stats = df.groupby('Pickup_Area')['Wait_Time_Minutes'].agg(['mean', 'std']).sort_values('mean')
bars = plt.bar(range(len(location_stats)), location_stats['mean'], 
               yerr=location_stats['std'], capsize=5, alpha=0.7, color='lightcoral')
plt.title('Average Taxi Wait Time by Pickup Location', fontsize=16, fontweight='bold')
plt.xlabel('Pickup Location', fontsize=12)
plt.ylabel('Average Wait Time (minutes)', fontsize=12)
plt.xticks(range(len(location_stats)), location_stats.index, rotation=45)
plt.grid(True, alpha=0.3)
# Add value labels on bars
for i, (bar, mean_val) in enumerate(zip(bars, location_stats['mean'])):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
             f'{mean_val:.1f}', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('2_wait_time_by_location.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. WAIT TIME BY HOUR OF DAY
plt.figure(figsize=(14, 6))
hourly_stats = df.groupby('hour')['Wait_Time_Minutes'].agg(['mean', 'count'])
plt.subplot(1, 2, 1)
plt.plot(hourly_stats.index, hourly_stats['mean'], marker='o', linewidth=3, markersize=8, color='blue')
plt.title('Average Wait Time by Hour', fontsize=14, fontweight='bold')
plt.xlabel('Hour of Day', fontsize=12)
plt.ylabel('Average Wait Time (minutes)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(range(0, 24))

plt.subplot(1, 2, 2)
plt.bar(hourly_stats.index, hourly_stats['count'], alpha=0.7, color='orange')
plt.title('Number of Taxi Requests by Hour', fontsize=14, fontweight='bold')
plt.xlabel('Hour of Day', fontsize=12)
plt.ylabel('Number of Requests', fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(range(0, 24))
plt.tight_layout()
plt.savefig('3_wait_time_by_hour.png', dpi=300, bbox_inches='tight')
plt.show()

# 4. WAIT TIME BY TRAFFIC LEVEL
plt.figure(figsize=(10, 6))
traffic_stats = df.groupby('Traffic_Level')['Wait_Time_Minutes'].agg(['mean', 'count'])
traffic_order = ['Low', 'Medium', 'High']
traffic_stats = traffic_stats.reindex(traffic_order)
colors = ['green', 'orange', 'red']
bars = plt.bar(traffic_stats.index, traffic_stats['mean'], color=colors, alpha=0.7)
plt.title('Taxi Wait Time vs Traffic Level', fontsize=16, fontweight='bold')
plt.xlabel('Traffic Level', fontsize=12)
plt.ylabel('Average Wait Time (minutes)', fontsize=12)
plt.grid(True, alpha=0.3)
# Add value labels and request counts
for bar, mean_val, count in zip(bars, traffic_stats['mean'], traffic_stats['count']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
             f'{mean_val:.1f} min\\n({count:,} requests)', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('4_wait_time_by_traffic.png', dpi=300, bbox_inches='tight')
plt.show()

# 5. WAIT TIME BY WEATHER
plt.figure(figsize=(10, 6))
weather_stats = df.groupby('Weather')['Wait_Time_Minutes'].agg(['mean', 'count']).sort_values('mean')
colors = ['lightblue', 'gray', 'darkblue']
bars = plt.bar(weather_stats.index, weather_stats['mean'], color=colors, alpha=0.7)
plt.title('Taxi Wait Time vs Weather Conditions', fontsize=16, fontweight='bold')
plt.xlabel('Weather Condition', fontsize=12)
plt.ylabel('Average Wait Time (minutes)', fontsize=12)
plt.grid(True, alpha=0.3)
# Add value labels
for bar, mean_val, count in zip(bars, weather_stats['mean'], weather_stats['count']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
             f'{mean_val:.1f} min\\n({count:,} requests)', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('5_wait_time_by_weather.png', dpi=300, bbox_inches='tight')
plt.show()

# 6. WAIT TIME BY DAY OF WEEK
plt.figure(figsize=(12, 6))
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_stats = df.groupby('Day_Of_Week')['Wait_Time_Minutes'].agg(['mean', 'count']).reindex(day_order)
colors = ['lightcoral' if day in ['Saturday', 'Sunday'] else 'lightblue' for day in day_order]
bars = plt.bar(day_stats.index, day_stats['mean'], color=colors, alpha=0.7)
plt.title('Taxi Wait Time by Day of Week', fontsize=16, fontweight='bold')
plt.xlabel('Day of Week', fontsize=12)
plt.ylabel('Average Wait Time (minutes)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
# Add value labels
for bar, mean_val in zip(bars, day_stats['mean']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, 
             f'{mean_val:.1f}', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('6_wait_time_by_day.png', dpi=300, bbox_inches='tight')
plt.show()

# 7. RUSH HOUR vs NON-RUSH HOUR WAIT TIMES
plt.figure(figsize=(10, 6))
rush_data = [df[df['rush_hour']==0]['Wait_Time_Minutes'], df[df['rush_hour']==1]['Wait_Time_Minutes']]
box_plot = plt.boxplot(rush_data, labels=['Non-Rush Hour\\n(Other times)', 'Rush Hour\\n(7-9 AM, 5-7 PM)'], 
                      patch_artist=True)
box_plot['boxes'][0].set_facecolor('lightgreen')
box_plot['boxes'][1].set_facecolor('lightcoral')
plt.title('Taxi Wait Time: Rush Hour vs Non-Rush Hour', fontsize=16, fontweight='bold')
plt.ylabel('Wait Time (minutes)', fontsize=12)
plt.grid(True, alpha=0.3)
# Add statistics
non_rush_mean = df[df['rush_hour']==0]['Wait_Time_Minutes'].mean()
rush_mean = df[df['rush_hour']==1]['Wait_Time_Minutes'].mean()
plt.text(1, non_rush_mean + 2, f'Avg: {non_rush_mean:.1f} min', ha='center', fontweight='bold')
plt.text(2, rush_mean + 2, f'Avg: {rush_mean:.1f} min', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('7_rush_hour_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 8. WEEKEND vs WEEKDAY WAIT TIMES
plt.figure(figsize=(10, 6))
weekend_data = [df[df['is_weekend']==0]['Wait_Time_Minutes'], df[df['is_weekend']==1]['Wait_Time_Minutes']]
box_plot = plt.boxplot(weekend_data, labels=['Weekday\\n(Mon-Fri)', 'Weekend\\n(Sat-Sun)'], 
                      patch_artist=True)
box_plot['boxes'][0].set_facecolor('lightblue')
box_plot['boxes'][1].set_facecolor('lightyellow')
plt.title('Taxi Wait Time: Weekday vs Weekend', fontsize=16, fontweight='bold')
plt.ylabel('Wait Time (minutes)', fontsize=12)
plt.grid(True, alpha=0.3)
# Add statistics
weekday_mean = df[df['is_weekend']==0]['Wait_Time_Minutes'].mean()
weekend_mean = df[df['is_weekend']==1]['Wait_Time_Minutes'].mean()
plt.text(1, weekday_mean + 2, f'Avg: {weekday_mean:.1f} min', ha='center', fontweight='bold')
plt.text(2, weekend_mean + 2, f'Avg: {weekend_mean:.1f} min', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('8_weekend_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 9. CORRELATION ANALYSIS - FACTORS AFFECTING WAIT TIME
plt.figure(figsize=(10, 8))
# Select numerical columns for correlation
corr_cols = ['Wait_Time_Minutes', 'Drivers_Available', 'hour', 'day_num', 'rush_hour', 'is_weekend']
corr_matrix = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0, 
            square=True, fmt='.3f', cbar_kws={"shrink": .8})
plt.title('Correlation Matrix: Factors Affecting Taxi Wait Time', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('9_correlation_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n=== MACHINE LEARNING MODELS FOR WAIT TIME PREDICTION ===")

# Prepare features for modeling
feature_cols = ['Drivers_Available', 'hour', 'day_num', 'rush_hour', 'is_weekend']

# Encode categorical features
le_pickup = LabelEncoder()
df['Pickup_Area_encoded'] = le_pickup.fit_transform(df['Pickup_Area'])
feature_cols.append('Pickup_Area_encoded')

le_traffic = LabelEncoder()
df['Traffic_Level_encoded'] = le_traffic.fit_transform(df['Traffic_Level'])
feature_cols.append('Traffic_Level_encoded')

le_weather = LabelEncoder()
df['Weather_encoded'] = le_weather.fit_transform(df['Weather'])
feature_cols.append('Weather_encoded')

le_ride = LabelEncoder()
df['Ride_Type_encoded'] = le_ride.fit_transform(df['Ride_Type'])
feature_cols.append('Ride_Type_encoded')

X = df[feature_cols]
y = df['Wait_Time_Minutes']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features for Linear Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train models
models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42)
}

results = {}
print("\\nTraining models to predict taxi wait times...")

for name, model in models.items():
    print(f"Training {name}...")
    
    if name == 'Linear Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = {'model': model, 'rmse': rmse, 'mae': mae, 'r2': r2}
    print(f"  RMSE: {rmse:.3f} minutes")
    print(f"  MAE: {mae:.3f} minutes") 
    print(f"  R²: {r2:.3f}")

# Plot model comparison
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
models_list = list(results.keys())
rmse_scores = [results[model]['rmse'] for model in models_list]
bars = plt.bar(models_list, rmse_scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
plt.title('Model Comparison: RMSE\\n(Lower is Better)', fontsize=12, fontweight='bold')
plt.ylabel('RMSE (minutes)')
plt.xticks(rotation=45)
for bar, score in zip(bars, rmse_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
             f'{score:.2f}', ha='center', va='bottom', fontweight='bold')

plt.subplot(1, 3, 2)
mae_scores = [results[model]['mae'] for model in models_list]
bars = plt.bar(models_list, mae_scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
plt.title('Model Comparison: MAE\\n(Lower is Better)', fontsize=12, fontweight='bold')
plt.ylabel('MAE (minutes)')
plt.xticks(rotation=45)
for bar, score in zip(bars, mae_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03, 
             f'{score:.2f}', ha='center', va='bottom', fontweight='bold')

plt.subplot(1, 3, 3)
r2_scores = [results[model]['r2'] for model in models_list]
bars = plt.bar(models_list, r2_scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
plt.title('Model Comparison: R²\\n(Higher is Better)', fontsize=12, fontweight='bold')
plt.ylabel('R² Score')
plt.xticks(rotation=45)
plt.ylim(0, 1)
for bar, score in zip(bars, r2_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
             f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

plt.suptitle('Machine Learning Models for Taxi Wait Time Prediction', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('10_model_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Save best model
best_model_name = min(results.keys(), key=lambda x: results[x]['rmse'])
best_model = results[best_model_name]['model']

print(f"\\nBest Model: {best_model_name}")
print(f"Best RMSE: {results[best_model_name]['rmse']:.3f} minutes")

# Save model files
if best_model_name == 'Linear Regression':
    joblib.dump(best_model, 'best_taxi_model.pkl')
    joblib.dump(scaler, 'feature_scaler.pkl')
else:
    joblib.dump(best_model, 'best_taxi_model.pkl')
    joblib.dump(None, 'feature_scaler.pkl')

# Save model info
model_info = {
    'feature_columns': feature_cols,
    'label_encoders': {
        'Pickup_Area': le_pickup,
        'Traffic_Level': le_traffic, 
        'Weather': le_weather,
        'Ride_Type': le_ride
    },
    'best_model': best_model_name
}
joblib.dump(model_info, 'model_info.pkl')

print("\\n=== ANALYSIS COMPLETE ===")
print("Generated visualizations focused on taxi wait times:")
print("1. Wait time distribution")
print("2. Wait time by pickup location") 
print("3. Wait time by hour of day")
print("4. Wait time by traffic level")
print("5. Wait time by weather conditions")
print("6. Wait time by day of week")
print("7. Rush hour analysis")
print("8. Weekend analysis") 
print("9. Correlation analysis")
print("10. Model comparison")
print("\\nModel files saved for web application integration.")