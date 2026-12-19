# Diabetes Prediction Using a Feedforward Neural Network

## 1. Project Overview

This project uses a **Feedforward Neural Network (FNN)** to predict whether an individual has diabetes based on selected medical and demographic measurements.

The model is developed using Python and TensorFlow. It applies machine learning techniques to identify patterns in patient data and classify individuals into two categories:

- **0 – No Diabetes**
- **1 – Diabetes**

The project demonstrates the application of data preprocessing, feature scaling, class balancing, neural network development, model training and performance evaluation.

## 2. Objectives

The main objectives of this project are to:

- Explore and understand the diabetes dataset.
- Analyse the relationship between patient measurements and diabetes outcomes.
- Prepare and preprocess data for machine learning.
- Address class imbalance using random oversampling.
- Develop a feedforward neural network using TensorFlow.
- Train and validate the model.
- Evaluate the model using test data.

## 3. Technologies and Libraries

The project uses the following technologies and Python libraries:

| Technology | Purpose |
|---|---|
| Python 3 | Main programming language |
| Jupyter Notebook / Google Colab | Development and execution environment |
| NumPy | Numerical operations and array manipulation |
| Pandas | Dataset loading and data manipulation |
| Matplotlib | Data visualisation and statistical plots |
| Scikit-learn | Data preprocessing and dataset splitting |
| Imbalanced-learn | Handling class imbalance through oversampling |
| TensorFlow / Keras | Building and training the neural network |

## 4. Dataset Description

The project uses the `diabetes.csv` dataset, which contains 768 records and 9 columns.

GET HERE: https://drive.google.com/file/d/1thSxj95Tfgz6I1KOFsmXz4OHv8FcLHk4/view?usp=drive_link

The dataset includes eight input features and one target variable. 

### Input Features

| Feature | Description |
|---|---|
| Pregnancies | Number of times the individual has been pregnant |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Triceps skinfold thickness |
| Insulin | Two-hour serum insulin level |
| BMI | Body Mass Index |
| DiabetesPedigreeFunction | A function representing family history-related diabetes risk |
| Age | Age of the individual |

### Target Variable

**Outcome** represents the diabetes classification:

- `0` – No diabetes.
- `1` – Diabetes.

### Dataset Distribution

The original dataset contains:

- 500 records classified as no diabetes.
- 268 records classified as diabetes.
- 768 records in total.

This indicates an imbalance between the two classes, which is addressed during preprocessing.

## 5. Project Workflow

The project follows these main stages:

1. Importing the required libraries.
2. Loading the diabetes dataset.
3. Exploring and analysing the data.
4. Visualising feature distributions.
5. Separating input features and target labels.
6. Standardising the input features.
7. Balancing the dataset using random oversampling.
8. Splitting the dataset into training, validation and testing sets.
9. Building the feedforward neural network.
10. Compiling and training the model.
11. Evaluating the model using test data.

## 6. Data Preprocessing

### 6.1 Loading the Dataset

Pandas is used to read the CSV dataset into a DataFrame.

```python
df = pd.read_csv('diabetes.csv')
```

The dataset is inspected using methods such as:

- `df.head()` – Displays the first five records.
- `df.columns` – Displays the column names.
- `df.shape` – Displays the dataset dimensions.

### 6.2 Data Visualisation

Matplotlib is used to generate histograms showing the distribution of the eight input features.

The visualisations compare individuals with diabetes against those without diabetes.

This helps examine how the different measurements are distributed across the two outcome classes.

### 6.3 Separating Features and Labels

The dataset is divided into:

- **X:** The eight input features.
- **y:** The target variable (`Outcome`).

```python
x = df[df.columns[:-1]].values
y = df[df.columns[-1]].values
```

### 6.4 Feature Standardisation

`StandardScaler` is used to standardise the input features.

Standardisation transforms numerical values so that features have approximately zero mean and unit variance.

```python
scaler = StandardScaler()
x = scaler.fit_transform(x)
```

This helps prevent features with larger numerical ranges from dominating the learning process.

### 6.5 Handling Class Imbalance

The original dataset contains more records for individuals without diabetes than for individuals with diabetes.

`RandomOverSampler` is used to balance the two classes by randomly duplicating samples from the minority class.

```python
over = RandomOverSampler()
x, y = over.fit_resample(x, y)
```

After oversampling, the dataset contains:

- 500 records without diabetes.
- 500 records with diabetes.
- 1,000 records in total.

## 7. Dataset Splitting

The balanced dataset is divided into three subsets:

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 60% | 600 |
| Validation | 20% | 200 |
| Testing | 20% | 200 |
| **Total** | **100%** | **1,000** |

The `train_test_split()` function from Scikit-learn is used.

- **Training set:** Used to train the neural network.
- **Validation set:** Used to monitor performance during training.
- **Testing set:** Used to evaluate the trained model on unseen test samples.

## 8. Feedforward Neural Network Architecture

The project uses a sequential neural network created with TensorFlow and Keras.

The architecture consists of three dense layers:

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 8 features | — |
| Hidden Layer 1 | 16 | ReLU |
| Hidden Layer 2 | 16 | ReLU |
| Output Layer | 1 | Sigmoid |

### Activation Functions

**ReLU (Rectified Linear Unit)**

Used in the hidden layers to introduce non-linearity and help the network learn complex relationships.

**Sigmoid**

Used in the output layer to produce a value between 0 and 1, representing the model's predicted probability for the positive class.

### Model Implementation

```python
model = tf.keras.Sequential([
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
```

## 9. Model Compilation

The model is compiled using the following configuration:

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Binary Crossentropy |
| Evaluation Metric | Accuracy |

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=['accuracy']
)
```

**Adam Optimizer:** Adjusts the network weights during training to minimise the loss.

**Binary Crossentropy:** Measures the difference between predicted probabilities and actual binary labels.

**Accuracy:** Measures the proportion of correctly classified samples.

## 10. Model Training

The neural network is trained using the training dataset.

The following training configuration is applied:

- Epochs: 20
- Batch size: 16
- Validation data: Validation dataset

```python
model.fit(
    x_train,
    y_train,
    epochs=20,
    batch_size=16,
    validation_data=(x_valid, y_valid)
)
```

During training, the model updates its internal weights to improve its predictions. Validation accuracy and validation loss are monitored after each epoch.

## 11. Model Evaluation

After training, the model is evaluated using the test dataset.

```python
model.evaluate(x_test, y_test)
```

### Evaluation Results

The recorded test results are:

| Metric | Result |
|---|---:|
| Test Loss | 0.4630 |
| Test Accuracy | 79.50% |

The model achieved approximately **79.5% test accuracy** on the test dataset.

This means that it correctly classified approximately 79.5% of the test samples.

## 12. Project Structure

The project can be organised as follows:

```text
Diabetes-Prediction/
│
├── feedforwardnn.ipynb
├── diabetes.csv
└── README.md
```

| File | Description |
|---|---|
| `feedforwardnn.ipynb` | Jupyter Notebook containing the data analysis, preprocessing, neural network implementation, training and evaluation. |
| `diabetes.csv` | Dataset containing patient measurements and diabetes outcome labels. |
| `README.md` | Documentation explaining the project and its implementation. |

## 13. Installation and Requirements

### Requirements

- Python 3
- Jupyter Notebook or Google Colab
- Required Python libraries

### Install Dependencies

Run the following command to install the required libraries:

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow imbalanced-learn
```

### Running the Project

1. Clone or download the project repository.
2. Ensure that `diabetes.csv` is available in the notebook's working directory.
3. Open `feedforwardnn.ipynb` using Jupyter Notebook or Google Colab.
4. Install the required dependencies.
5. Execute the notebook cells sequentially.
6. Review the visualisations, training history and final evaluation results.

## 14. Limitations

- The model is trained using a relatively small dataset of 768 original records.
- Random oversampling duplicates existing minority-class samples rather than introducing new information.
- Accuracy alone does not provide a complete picture of classification performance.
- The model's predictions depend on the quality and representativeness of the input data.
- The current implementation is an educational machine learning project and is not clinically validated.

## 15. Future Improvements

Possible improvements include:

- Adding a confusion matrix.
- Calculating precision, recall and F1-score.
- Generating ROC curves and AUC scores.
- Experimenting with different neural network architectures.
- Applying techniques to reduce overfitting.
- Comparing the neural network with other classification algorithms.
- Saving the trained model for future predictions.
- Developing a simple user interface for entering patient measurements.

## 16. Disclaimer

This project is intended for educational and research purposes only. It is not a medical diagnostic system and should not be used to diagnose diabetes or make clinical decisions. Medical assessments should be conducted by qualified healthcare professionals.

## 17. Author

Developed as a Python-based machine learning project demonstrating the use of feedforward neural networks for binary classification.
