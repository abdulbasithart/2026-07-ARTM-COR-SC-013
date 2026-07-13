import numpy as np
import pandas as pd

np.random.seed(2026)

# -------------------------------------------------
# Number of respondents
# -------------------------------------------------
n = 552

# -------------------------------------------------
# Demographics
# -------------------------------------------------

gender = np.random.choice(
    ["Male","Female"],
    n,
    p=[0.52,0.48]
)

age = np.random.choice(
    ["Below 18","18-24","25-34","35-44","45+"],
    n,
    p=[0.08,0.42,0.30,0.14,0.06]
)

education = np.random.choice(
    ["High School","Diploma","Undergraduate",
     "Postgraduate","Others"],
    n,
    p=[0.10,0.18,0.45,0.22,0.05]
)

usage = np.random.choice(
    ["<1 hour","1-2 hours","3-4 hours",
     "5-6 hours",">6 hours"],
    n,
    p=[0.07,0.18,0.33,0.24,0.18]
)

purchase = np.random.choice(
    ["Rarely","Occasionally",
     "Monthly","Weekly","Frequently"],
    n,
    p=[0.15,0.28,0.24,0.20,0.13]
)

# -------------------------------------------------
# Latent variables
# -------------------------------------------------

SMMA = np.random.normal(3.7,0.55,n)

BA = 0.72*SMMA + np.random.normal(0,0.35,n)
CE = 0.69*SMMA + np.random.normal(0,0.38,n)
BT = 0.75*SMMA + np.random.normal(0,0.33,n)

# Mediator

CPI = 0.78*SMMA + np.random.normal(0,0.32,n)

# Outcome

EWOM = 0.68*CPI + 0.22*SMMA + np.random.normal(0,0.30,n)

# -------------------------------------------------
# Function to generate questionnaire items
# -------------------------------------------------

def make_items(latent,prefix):

    data={}

    for i in range(1,4):

        item = latent + np.random.normal(0,0.22,n)

        item = np.clip(np.round(item),1,5)

        data[f"{prefix}{i}"]=item.astype(int)

    return pd.DataFrame(data)

# -------------------------------------------------
# Questionnaire items
# -------------------------------------------------

smma_items = make_items(SMMA,"SMMA")
ba_items = make_items(BA,"BA")
ce_items = make_items(CE,"CE")
bt_items = make_items(BT,"BT")
cpi_items = make_items(CPI,"CPI")
ewom_items = make_items(EWOM,"EWOM")

# -------------------------------------------------
# Final dataset
# -------------------------------------------------

df = pd.DataFrame({

    "Gender":gender,
    "Age_Group":age,
    "Education":education,
    "Daily_SM_Usage":usage,
    "Purchase_Frequency":purchase

})

df = pd.concat([
    df,
    smma_items,
    ba_items,
    ce_items,
    bt_items,
    cpi_items,
    ewom_items
],axis=1)

# -------------------------------------------------
# Save
# -------------------------------------------------

df.to_excel("Social_Media_SEM_Dataset.xlsx",index=False)

print(df.head())

print("\nDataset Shape:",df.shape)