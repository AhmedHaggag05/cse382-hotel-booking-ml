# **GENERAL CLEANING FOR ALL MODELS**
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import FunctionTransformer

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "raw" / "H2.csv")

print(df.head())
print(df.shape)
pd.set_option('display.max_columns', None)
print(df.describe(include='all').T)
print(df.info())
print(df['Company'].isnull().sum())
print((df['Company'] == 'NULL').count())
print((df['Company'].isnull()).sum())

"""# **Stripping Strings**"""

"""The columns are not alligned so str.strip() function that removes white spaces is used to only show who contains NULL as Text"""
print((df['Company'].str.strip() == "NULL").sum())
"""We have to trim the extra spaces"""
"""White Spaces Are in objects and strings only so loop over columns and check if they have extra spaces after stripping"""
for c in df.columns:
    if df[c].dtype == 'object' or str(df[c].dtype) in ('str', 'string'):
        if (df[c] != df[c].str.strip()).any():
            print(c)

"""
Columns to delete in it white spaces
-Meal
-Country
-ReservedRoomType
-AssignedRoomType
-DepositType
-Agent
-Company
"""

"""Begin Stripping for those columns"""

cols = ['Meal', 'Country', 'ReservedRoomType',
        'AssignedRoomType', 'DepositType', 'Agent', 'Company']

for c in cols:
    df[c] = df[c].str.strip()

""" 'NULL             ' """
print((df['Company'] == "NULL").sum())
print(df['Company'].unique()[:50]) #To see that there is no white spaces in all values of this column
print(df.duplicated().sum())

print(df.info())
print(df.describe())

"""# **Replace Nulls as text with actual NaN**"""

df = df.replace('NULL', np.nan) #Make the Nulls to be actual nulls in the dataset

print(df['Company'].isnull().sum())

print(df.info())

#df[['Company', 'Agent']] = df[['Company', 'Agent']].fillna(0)

print(df.info())

#print(df['Country'].mode()[0]) Done in pipelining

#df['Country'] = df['Country'].fillna(df['Country'].mode()[0]) #fILLCountry Nulls with the most repeated value as it is categorical Will be done in pipelining

#print(df['Country'].mode()[0]) Done in Pipelining

print(df.info())

#print(df['Children'].mode([0])) #Fill with mode
#df['Children'] = df['Children'].fillna(df['Children'].mode()[0]) Done in pipelining
print(df.info())