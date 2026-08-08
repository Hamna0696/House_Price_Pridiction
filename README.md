# Task 6: House Price Prediction

## Objective

The objective of this project is to predict house prices using property features such as total square footage, number of bedrooms, and location.

## Dataset

The project uses the **Bengaluru House Prices Dataset**:

`bengaluru_house_prices.csv`

The dataset contains house/property information including:
- `total_sqft` — total area of the property
- `size` — property size, such as number of bedrooms
- `location` — property location
- `price` — target house price

## Project Workflow

### 1. Upload Dataset
The dataset is uploaded in Google Colab using:

```python
from google.colab import files
uploaded = files.upload()
```

### 2. Import Libraries

The project uses:
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

The machine-learning tools used include:
- `train_test_split`
- `LabelEncoder`
- `LinearRegression`
- `mean_absolute_error`
- `mean_squared_error`

### 3. Load the Dataset

The CSV file is loaded into a Pandas DataFrame:

```python
df = pd.read_csv("bengaluru_house_prices.csv")
```

The first few records are displayed to understand the dataset.

### 4. Check Missing Values

Missing values are checked using:

```python
df.isnull().sum()
```

Only the required columns are selected:

```python
df = df[['total_sqft','size','location','price']]
```

Rows containing missing values are then removed.

### 5. Extract Number of Bedrooms

The number of bedrooms is extracted from the `size` column.

For example, a value such as `2 BHK` is converted into the numeric value `2`.

```python
df['bedrooms'] = df['size'].str.extract('(\d+)')
df['bedrooms'] = df['bedrooms'].astype(int)
```

### 6. Clean Square Footage

Rows containing ranges in `total_sqft` are removed, and the remaining values are converted into numeric values.

```python
df = df[df['total_sqft'].str.contains('-') == False]
df['total_sqft'] = pd.to_numeric(df['total_sqft'], errors='coerce')
df = df.dropna()
```

### 7. Encode Location

Since machine-learning models require numerical input, the location values are converted into numerical labels using `LabelEncoder`.

```python
le = LabelEncoder()
df['location'] = le.fit_transform(df['location'])
```

### 8. Select Features and Target

The model uses three input features:

- Total square footage
- Number of bedrooms
- Location

The target variable is the house price.

```python
X = df[['total_sqft','bedrooms','location']]
y = df['price']
```

### 9. Train-Test Split

The dataset is divided into training and testing sets using an 80/20 split.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### 10. Train Regression Model

A **Linear Regression** model is trained on the training data.

```python
model = LinearRegression()
model.fit(X_train, y_train)
```

### 11. Predict House Prices

The trained model predicts prices for the test dataset.

```python
y_pred = model.predict(X_test)
```

### 12. Model Evaluation

The model is evaluated using two required metrics.

#### Mean Absolute Error (MAE)

```python
mae = mean_absolute_error(y_test, y_pred)
print("MAE =", mae)
```

MAE represents the average absolute difference between actual and predicted house prices.

#### Root Mean Squared Error (RMSE)

```python
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE =", rmse)
```

RMSE measures prediction error while giving greater weight to larger errors.

### 13. Actual vs Predicted Visualization

A scatter plot is created to compare actual house prices with predicted prices.

```python
plt.scatter(y_test, y_pred)
```

This visualization helps assess how closely the model's predictions follow the actual house prices.

### 14. Prediction Comparison

A comparison table is created containing actual and predicted prices:

```python
comparison = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price': y_pred
})
```

## Skills Demonstrated

- Data preprocessing
- Missing-value handling
- Feature extraction
- Data cleaning
- Label encoding
- Regression modeling
- Train-test splitting
- Model evaluation
- MAE and RMSE
- Data visualization
- Real-estate data understanding

## Conclusion

This project demonstrates a complete basic machine-learning workflow for house price prediction. Property information is cleaned and transformed into numerical features, a Linear Regression model is trained, and its predictions are evaluated using MAE and RMSE. The actual-vs-predicted visualization provides an additional way to understand model performance.

## How to Run

1. Open the notebook in Google Colab.
2. Run the cells from top to bottom.
3. Upload `bengaluru_house_prices.csv` when prompted.
4. Check the MAE and RMSE results.
5. Review the actual-vs-predicted graph and comparison table.
