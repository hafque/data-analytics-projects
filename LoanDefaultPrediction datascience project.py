#!/usr/bin/env python
# coding: utf-8

# ![COUR_IPO.png](attachment:COUR_IPO.png)

# # Welcome to the Data Science Coding Challange!
# 
# Test your skills in a real-world coding challenge. Coding Challenges provide CS & DS Coding Competitions with Prizes and achievement badges!
# 
# CS & DS learners want to be challenged as a way to evaluate if they’re job ready. So, why not create fun challenges and give winners something truly valuable such as complimentary access to select Data Science courses, or the ability to receive an achievement badge on their Coursera Skills Profile - highlighting their performance to recruiters.

# ## Introduction
# 
# In this challenge, you'll get the opportunity to tackle one of the most industry-relevant machine learning problems with a unique dataset that will put your modeling skills to the test. Financial loan services are leveraged by companies across many industries, from big banks to financial institutions to government loans. One of the primary objectives of companies with financial loan services is to decrease payment defaults and ensure that individuals are paying back their loans as expected. In order to do this efficiently and systematically, many companies employ machine learning to predict which individuals are at the highest risk of defaulting on their loans, so that proper interventions can be effectively deployed to the right audience.
# 
# In this challenge, we will be tackling the loan default prediction problem on a very unique and interesting group of individuals who have taken financial loans. 
# 
# Imagine that you are a new data scientist at a major financial institution and you are tasked with building a model that can predict which individuals will default on their loan payments. We have provided a dataset that is a sample of individuals who received loans in 2021. 
# 
# This financial institution has a vested interest in understanding the likelihood of each individual to default on their loan payments so that resources can be allocated appropriately to support these borrowers. In this challenge, you will use your machine learning toolkit to do just that!

# ## Understanding the Datasets

# ### Train vs. Test
# In this competition, you’ll gain access to two datasets that are samples of past borrowers of a financial institution that contain information about the individual and the specific loan. One dataset is titled `train.csv` and the other is titled `test.csv`.
# 
# `train.csv` contains 70% of the overall sample (255,347 borrowers to be exact) and importantly, will reveal whether or not the borrower has defaulted on their loan payments (the “ground truth”).
# 
# The `test.csv` dataset contains the exact same information about the remaining segment of the overall sample (109,435 borrowers to be exact), but does not disclose the “ground truth” for each borrower. It’s your job to predict this outcome!
# 
# Using the patterns you find in the `train.csv` data, predict whether the borrowers in `test.csv` will default on their loan payments, or not.

# ### Dataset descriptions
# Both `train.csv` and `test.csv` contain one row for each unique Loan. For each Loan, a single observation (`LoanID`) is included during which the loan was active. 
# 
# In addition to this identifier column, the `train.csv` dataset also contains the target label for the task, a binary column `Default` which indicates if a borrower has defaulted on payments.
# 
# Besides that column, both datasets have an identical set of features that can be used to train your model to make predictions. Below you can see descriptions of each feature. Familiarize yourself with them so that you can harness them most effectively for this machine learning task!

# In[2]:


import pandas as pd
data_descriptions = pd.read_csv('data_descriptions.csv')
pd.set_option('display.max_colwidth', None)
data_descriptions


# ## How to Submit your Predictions to Coursera
# Submission Format:
# 
# In this notebook you should follow the steps below to explore the data, train a model using the data in `train.csv`, and then score your model using the data in `test.csv`. Your final submission should be a dataframe (call it `prediction_df` with two columns and exactly 109,435 rows (plus a header row). The first column should be `LoanID` so that we know which prediction belongs to which observation. The second column should be called `predicted_probability` and should be a numeric column representing the __likelihood that the borrower will default__.
# 
# Your submission will show an error if you have extra columns (beyond `LoanID` and `predicted_probability`) or extra rows. The order of the rows does not matter.
# 
# The naming convention of the dataframe and columns are critical for our autograding, so please make sure to use the exact naming conventions of `prediction_df` with column names `LoanID` and `predicted_probability`!
# 
# To determine your final score, we will compare your `predicted_probability` predictions to the source of truth labels for the observations in `test.csv` and calculate the [ROC AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html). We choose this metric because we not only want to be able to predict which loans will default, but also want a well-calibrated likelihood score that can be used to target interventions and support most accurately.

# ## Import Python Modules
# 
# First, import the primary modules that will be used in this project. Remember as this is an open-ended project please feel free to make use of any of your favorite libraries that you feel may be useful for this challenge. For example some of the following popular packages may be useful:
# 
# - pandas
# - numpy
# - Scipy
# - Scikit-learn
# - keras
# - maplotlib
# - seaborn
# - etc, etc

# In[3]:


# Import required packages

# Data packages
import pandas as pd
import numpy as np

# Machine Learning / Classification packages
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier

# Visualization Packages
from matplotlib import pyplot as plt
import seaborn as sns
get_ipython().run_line_magic('matplotlib', 'inline')


# In[4]:


# Import any other packages you may want to use
import os

print("Current working directory:", os.getcwd())
print("Files in directory:", os.listdir())


# ## Load the Data
# 
# Let's start by loading the dataset `train.csv` into a dataframe `train_df`, and `test.csv` into a dataframe `test_df` and display the shape of the dataframes.

# In[4]:


train_df = pd.read_csv("train.csv")
print('train_df Shape:', train_df.shape)
train_df.head()


# In[5]:


test_df = pd.read_csv("test.csv")
print('test_df Shape:', test_df.shape)
test_df.head()


# ## Explore, Clean, Validate, and Visualize the Data (optional)
# 
# Feel free to explore, clean, validate, and visualize the data however you see fit for this competition to help determine or optimize your predictive model. Please note - the final autograding will only be on the accuracy of the `prediction_df` predictions.

# In[ ]:


# from sklearn.ensemble import GradientBoostingClassifier

# final_model = GradientBoostingClassifier(
#     n_estimators=200,
#     learning_rate=0.05,
#     max_depth=3,
#     random_state=42
# )

# final_model.fit(X_encoded, y)# your code here (optional)
# # Step 2: Explore & Validate
# # ===============================
# print(train.info())
# print(train.describe())
# print(train['Default'].value_counts())

# sns.countplot(x='Default', data=train)
# plt.show()

# # ===============================
# # Step 3: Clean Data
# # ===============================
# numeric_features = ['Age','Income','LoanAmount','CreditScore','MonthsEmployed','NumCreditLines','InterestRate','LoanTerm','DTIRatio']
# # categorical_features = ['Education','EmploymentType','MaritalStatus','HasMortgage','HasDependents','LoanPurpose','HasCoSigner']

# # # Fill numeric features with median
# # for col in numeric_features:
# #     train[col].fillna(train[col].median(), inplace=True)
# #     test[col].fillna(test[col].median(), inplace=True)

# # # Fill categorical features with mode
# # for col in categorical_features:
# #     train[col].fillna(train[col].mode()[0], inplace=True)
# #     test[col].fillna(test[col].mode()[0], inplace=True)

# # # ===============================
# # # Step 4: Encode Categorical Features
# # # ===============================
# # X_train = pd.get_dummies(train.drop(['LoanID','Default'], axis=1), drop_first=True)
# # X_test = pd.get_dummies(test.drop(['LoanID'], axis=1), drop_first=True)

# # # Align columns (train & test must match)
# # X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# # y = train['Default']
# # X_encoded = X_train.copy()  # ready for model

# # # ===============================
# # # Step 5: Train Gradient Boosting Model
# # # ===============================
# # final_model = GradientBoostingClassifier(
# #     n_estimators=200,
# #     learning_rate=0.05,
# #     max_depth=3,
# #     random_state=42
# # )
# # final_model.fit(X_encoded, y)

# # # Optional: Feature Importance Plot
# # feat_importances = pd.Series(final_model.feature_importances_, index=X_encoded.columns)
# # feat_importances.nlargest(10).sort_values().plot(kind='barh', title='Top 10 Feature Importances')
# # plt.show()

# # # ===============================
# # # Step 6: Predict on Test Set
# # # ===============================
# # pred_probs = final_model.predict_proba(X_test)[:, 1]

# # prediction_df = pd.DataFrame({
# #     'LoanID': test['LoanID'],
# #     'predicted_probability': pred_probs
# # })

# # # Save submission
# # prediction_df.to_csv('submission.csv', index=False)
# # print("Submission file created: submission.csv")

# #  ===============================
# # Step 2: Explore & Validate
# # ===============================
# print(train.info())
# print(train.describe())
# print(train['Default'].value_counts())

# sns.countplot(x='Default', data=train)
# plt.show()

# # ===============================
# # Step 3: Clean Data
# # ===============================
# numeric_features = ['Age','Income','LoanAmount','CreditScore','MonthsEmployed','NumCreditLines','InterestRate','LoanTerm','DTIRatio']
# categorical_features = ['Education','EmploymentType','MaritalStatus','HasMortgage','HasDependents','LoanPurpose','HasCoSigner']

# # Fill numeric features with median
# for col in numeric_features:
#     train[col].fillna(train[col].median(), inplace=True)
#     test[col].fillna(test[col].median(), inplace=True)

# # Fill categorical features with mode
# for col in categorical_features:
#     train[col].fillna(train[col].mode()[0], inplace=True)
#     test[col].fillna(test[col].mode()[0], inplace=True)

# # ===============================
# # Step 4: Encode Categorical Features
# # ===============================
# X_train = pd.get_dummies(train.drop(['LoanID','Default'], axis=1), drop_first=True)
# X_test = pd.get_dummies(test.drop(['LoanID'], axis=1), drop_first=True)

# # Align columns (train & test must match)
# X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# y = train['Default']
# X_encoded = X_train.copy()  # ready for model

# # ===============================
# # Step 5: Train Gradient Boosting Model
# # ===============================
# final_model = GradientBoostingClassifier(
#     n_estimators=200,
#     learning_rate=0.05,
#     max_depth=3,
#     random_state=42
# )
# final_model.fit(X_encoded, y)

# # Optional: Feature Importance Plot
# feat_importances = pd.Series(final_model.feature_importances_, index=X_encoded.columns)
# feat_importances.nlargest(10).sort_values().plot(kind='barh', title='Top 10 Feature Importances')
# plt.show()

# # ===============================
# # Step 6: Predict on Test Set
# # ===============================
# pred_probs = final_model.predict_proba(X_test)[:, 1]

# prediction_df = pd.DataFrame({
#     'LoanID': test['LoanID'],
#     'predicted_probability': pred_probs
# })

# # Save submission
# prediction_df.to_csv('submission.csv', index=False)
# print("Submission file created: submission.csv")


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from datetime import datetime
import os

# -------------------------------
# Step 1: Load Data
# -------------------------------
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# Step 2: Explore & Validate
# -------------------------------
print(train.info())
print(train.describe())
print(train['Default'].value_counts())

sns.countplot(x='Default', data=train)
plt.show()

# -------------------------------
# Step 3: Clean Data
# -------------------------------
numeric_features = ['Age','Income','LoanAmount','CreditScore','MonthsEmployed','NumCreditLines','InterestRate','LoanTerm','DTIRatio']
categorical_features = ['Education','EmploymentType','MaritalStatus','HasMortgage','HasDependents','LoanPurpose','HasCoSigner']

for col in numeric_features:
    train[col].fillna(train[col].median(), inplace=True)
    test[col].fillna(test[col].median(), inplace=True)

for col in categorical_features:
    train[col].fillna(train[col].mode()[0], inplace=True)
    test[col].fillna(test[col].mode()[0], inplace=True)

# -------------------------------
# Step 4: Encode Categorical Features
# -------------------------------
X_train = pd.get_dummies(train.drop(['LoanID','Default'], axis=1), drop_first=True)
X_test = pd.get_dummies(test.drop(['LoanID'], axis=1), drop_first=True)

# Align columns
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

y = train['Default']

# -------------------------------
# Step 5: Train Gradient Boosting Model
# -------------------------------
final_model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)
final_model.fit(X_train, y)

# Feature importance plot (optional)
feat_importances = pd.Series(final_model.feature_importances_, index=X_train.columns)
feat_importances.nlargest(10).sort_values().plot(kind='barh', title='Top 10 Feature Importances')
plt.show()

# -------------------------------
# Step 6: Predict on Test Set
# -------------------------------
pred_probs = final_model.predict_proba(X_test)[:, 1]

prediction_df = pd.DataFrame({
    'LoanID': test['LoanID'],
    'predicted_probability': pred_probs
})

# -------------------------------
# Step 7: Save submission with timestamp
# -------------------------------
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
submission_filename = f'submission_{timestamp}.csv'
prediction_df.to_csv(submission_filename, index=False)

print(f"Submission file created: {submission_filename}")
print("Files in current directory:", os.listdir())


# ## Make predictions (required)
# 
# Remember you should create a dataframe named `prediction_df` with exactly 109,435 entries plus a header row attempting to predict the likelihood of borrowers to default on their loans in `test_df`. Your submission will throw an error if you have extra columns (beyond `LoanID` and `predicted_probaility`) or extra rows.
# 
# The file should have exactly 2 columns:
# `LoanID` (sorted in any order)
# `predicted_probability` (contains your numeric predicted probabilities between 0 and 1, e.g. from `estimator.predict_proba(X, y)[:, 1]`)
# 
# The naming convention of the dataframe and columns are critical for our autograding, so please make sure to use the exact naming conventions of `prediction_df` with column names `LoanID` and `predicted_probability`!

# ### Example prediction submission:
# 
# The code below is a very naive prediction method that simply predicts loan defaults using a Dummy Classifier. This is used as just an example showing the submission format required. Please change/alter/delete this code below and create your own improved prediction methods for generating `prediction_df`.

# **PLEASE CHANGE CODE BELOW TO IMPLEMENT YOUR OWN PREDICTIONS**

# In[ ]:


# # ### PLEASE CHANGE THIS CODE TO IMPLEMENT YOUR OWN PREDICTIONS

# # # Fit a dummy classifier on the feature columns in train_df:
# # dummy_clf = DummyClassifier(strategy="stratified")
# # dummy_clf.fit(train_df.drop(['LoanID', 'Default'], axis=1), train_df.Default)
predicted_probability = final_model.predict_proba(X_test)[:, 1]  # [:, 1] gives probability of class 1


# In[ ]:


### PLEASE CHANGE THIS CODE TO IMPLEMENT YOUR OWN PREDICTIONS
prediction_df = pd.DataFrame({
    'LoanID': test['LoanID'],                   # use LoanID from test dataset
    'predicted_probability': predicted_probability  # predicted probabilities
})


# In[17]:


### PLEASE CHANGE THIS CODE TO IMPLEMENT YOUR OWN PREDICTIONS
prediction_df = pd.DataFrame({
    'LoanID': test['LoanID'],                  # Test Loan IDs
    'predicted_probability': predicted_probability  # Predicted probabilities
})
print(prediction_df.shape)   # Should output: (109435, 2)
prediction_df.head()


# In[31]:


### PLEASE CHANGE THIS CODE TO IMPLEMENT YOUR OWN PREDICTIONS

# View our 'prediction_df' dataframe as required for submission.
# Ensure it should contain 104,480 rows and 2 columns 'CustomerID' and 'predicted_probaility'
prediction_df.to_csv("prediction_submission.csv", index=False)
import pandas as pd
submission = pd.read_csv("prediction_submission.csv")
print(submission.shape)
print(submission.head())


# **PLEASE CHANGE CODE ABOVE TO IMPLEMENT YOUR OWN PREDICTIONS**

# ## Final Tests - **IMPORTANT** - the cells below must be run prior to submission
# 
# Below are some tests to ensure your submission is in the correct format for autograding. The autograding process accepts a csv `prediction_submission.csv` which we will generate from our `prediction_df` below. Please run the tests below an ensure no assertion errors are thrown.

# In[32]:


# # FINAL TEST CELLS - please make sure all of your code is above these test cells
# X_train, y, X_test are ready from previous steps
from sklearn.ensemble import GradientBoostingClassifier

# Initialize your model
final_model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

# Train the model
final_model.fit(X_train, y)


# In[33]:


# FINAL TEST CELLS - please make sure all of your code is above these test cells

# Predict probabilities (required for submission)
predicted_probability = final_model.predict_proba(X_test)[:, 1]


# In[34]:


# FINAL TEST CELLS - please make sure all of your code is above these test cells
# Combine LoanID with predicted probabilities
prediction_df = pd.DataFrame({
    'LoanID': test_df['LoanID'],            # must be exactly this column name
    'predicted_probability': predicted_probability  # must be exactly this column name
})

# Check shape and first rows
print(prediction_df.shape)  # Should be (109435, 2)
print(prediction_df.head())


# In[ ]:


# FINAL TEST CELLS - please make sure all of your code is above these test cells
prediction_df.to_csv("prediction_submission.csv", index=False)


# In[ ]:


# FINAL TEST CELLS - please make sure all of your code is above these test cells
submission = pd.read_csv("prediction_submission.csv")

assert isinstance(submission, pd.DataFrame), 'You should have a dataframe named prediction_df.'
assert submission.columns[0] == 'LoanID', 'The first column name should be LoanID.'
assert submission.columns[1] == 'predicted_probability', 'The second column name should be predicted_probability.'
assert submission.shape[0] == 109435, 'The dataframe prediction_df should have 109435 rows.'
assert submission.shape[1] == 2, 'The dataframe prediction_df should have 2 columns.'

print("All final tests passed ✅")


# ## SUBMIT YOUR WORK!
# 
# Once we are happy with our `prediction_df` and `prediction_submission.csv` we can now submit for autograding! Submit by using the blue **Submit Assignment** at the top of your notebook. Don't worry if your initial submission isn't perfect as you have multiple submission attempts and will obtain some feedback after each submission!

# In[ ]:




