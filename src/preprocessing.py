from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # Save plots without opening GUI windows.
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "outputs" / "figures"


# **GENERAL CLEANING FOR ALL MODELS**
def load_clean_data():
    df = pd.read_csv(ROOT / "data" / "raw" / "H2.csv")

    # print(df.head())
    # print(df.shape)
    # pd.set_option('display.max_columns', None)
    # print(df.describe(include='all').T)
    # print(df.info())
    # print(df['Company'].isnull().sum())
    # print((df['Company'] == 'NULL').count())
    # print((df['Company'].isnull()).sum())

    # **Stripping Strings**

    # The columns are not alligned so str.strip() function that removes white spaces is used to only show who contains NULL as Text
    # print((df['Company'].str.strip() == "NULL").sum())
    # We have to trim the extra spaces
    # White Spaces Are in objects and strings only so loop over columns and check if they have extra spaces after stripping
    # for c in df.columns:
    #     if df[c].dtype == 'object' or str(df[c].dtype) in ('str', 'string'):
    #         if (df[c] != df[c].str.strip()).any():
    #             print(c)

    # Columns to delete in it white spaces
    # -Meal
    # -Country
    # -ReservedRoomType
    # -AssignedRoomType
    # -DepositType
    # -Agent
    # -Company

    # Begin Stripping for those columns

    cols = ['Meal', 'Country', 'ReservedRoomType',
            'AssignedRoomType', 'DepositType', 'Agent', 'Company']

    for c in cols:
        df[c] = df[c].str.strip()

    # 'NULL             '
    # print((df['Company'] == "NULL").sum())
    # print(df['Company'].unique()[:50]) #To see that there is no white spaces in all values of this column
    # print(df.duplicated().sum())

    # print(df.info())
    # print(df.describe())

    # **Replace Nulls as text with actual NaN**

    df = df.replace('NULL', np.nan) #Make the Nulls to be actual nulls in the dataset

    # print(df['Company'].isnull().sum())

    # print(df.info())

    #df[['Company', 'Agent']] = df[['Company', 'Agent']].fillna(0)

    # print(df.info())

    #print(df['Country'].mode()[0]) Done in pipelining

    #df['Country'] = df['Country'].fillna(df['Country'].mode()[0]) #fILLCountry Nulls with the most repeated value as it is categorical Will be done in pipelining

    #print(df['Country'].mode()[0]) Done in Pipelining

    # print(df.info())

    #print(df['Children'].mode([0])) #Fill with mode
    #df['Children'] = df['Children'].fillna(df['Children'].mode()[0]) Done in pipelining
    # print(df.info())

    # Fix data types
    #df['Children'] = df['Children'].astype(int)
    #df['Agent'] = df['Agent'].astype(int)
    #df['Company'] = df['Company'].astype(int)
    df['ReservationStatusDate'] = pd.to_datetime(df['ReservationStatusDate'])

    # **Removing Duplicates**

    # pd.set_option('display.max_columns', None)
    # How many duplicated rows
    # print(df.duplicated().sum())

    # Show the duplicated rows
    # print(df[df.duplicated()])

    # print(df.shape)
    df = df.drop_duplicates()
    # print(df.shape)

    # print(df.info())

    guest_counts = df[['Adults', 'Children', 'Babies']]
    zero_guest_bookings = guest_counts.eq(0).fillna(False).all(axis=1)
    return df.loc[~zero_guest_bookings]


def save_plot(filename):
    """Save the current figure and release it before creating the next plot."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.gcf()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    # print(f"Saved plot: {path}")


def run_eda(df):
    months = ['January','February','March','April','May','June','July',
              'August','September','October','November','December']

    skew_vals = df.skew(numeric_only=True)
    skewed_cols = skew_vals[skew_vals.abs() > 0.5]
    # print(skewed_cols)

    # 1. Canceled vs not canceled
    sns.countplot(x='IsCanceled', data=df)
    plt.title('Canceled vs Not Canceled')
    save_plot("01_canceled_vs_not_canceled.png")

    # 2. ADR distribution
    sns.histplot(df['ADR'], bins=60, kde=True)
    plt.title('ADR Distribution')
    save_plot("02_adr_distribution.png")

    # 3. Numeric columns histograms
    df.select_dtypes('number').hist(figsize=(16, 12), bins=30)
    plt.tight_layout()
    save_plot("03_numeric_histograms.png")

    # 4. Outliers
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ['ADR', 'LeadTime', 'StaysInWeekNights']):
        sns.boxplot(y=df[col], ax=ax)
        ax.set_title(col)
    plt.tight_layout()
    save_plot("04_outliers.png")

    # 5. Cancellation rate by deposit type
    df.groupby('DepositType')['IsCanceled'].mean().plot(kind='bar')
    plt.title('Cancellation Rate by Deposit Type')
    save_plot("05_cancellation_rate_by_deposit_type.png")

    # 6. Average ADR by month
    sns.barplot(x='ArrivalDateMonth', y='ADR', data=df, order=months)
    plt.xticks(rotation=45)
    plt.title('Average ADR by Month')
    plt.tight_layout()
    save_plot("06_average_adr_by_month.png")

    # 7. Cancellation rate by month
    sns.barplot(x='ArrivalDateMonth', y='IsCanceled', data=df, order=months)
    plt.xticks(rotation=45)
    plt.title('Cancellation Rate by Month')
    plt.tight_layout()
    save_plot("07_cancellation_rate_by_month.png")

    # 8. Lead time vs cancellation
    sns.boxplot(x='IsCanceled', y='LeadTime', data=df)
    plt.title('Lead Time vs Cancellation')
    save_plot("08_lead_time_vs_cancellation.png")

    # 9. Top 10 countries
    df['Country'].value_counts().head(10).plot(kind='bar')
    plt.title('Top 10 Countries')
    save_plot("09_top_10_countries.png")

    # 10. Correlation heatmap
    plt.figure(figsize=(12, 9))
    sns.heatmap(df.corr(numeric_only=True), cmap='coolwarm', center=0)
    plt.title('Correlation Heatmap')
    save_plot("10_correlation_heatmap.png")


# **SPLITTING TO TEST DATA + PIPELINING**

# **Splitting + Beginning of Pipelining for the 3 models : Regression ,Classification ,Clustering**

BASE = ['LeadTime', 'ArrivalDateYear', 'ArrivalDateMonth', 'ArrivalDateWeekNumber', 'ArrivalDateDayOfMonth',
        'StaysInWeekendNights', 'StaysInWeekNights', 'Adults', 'Children', 'Babies', 'Meal', 'Country',
        'MarketSegment', 'DistributionChannel', 'IsRepeatedGuest', 'PreviousCancellations',
        'PreviousBookingsNotCanceled', 'ReservedRoomType', 'DepositType', 'Agent', 'Company', 'CustomerType']
Configuration = {} #for base starter for all the models

Configuration['regression'] = dict(
    raw=BASE,
    num_log=['LeadTime', 'TotalNights', 'StaysInWeekendNights', 'StaysInWeekNights',
             'PreviousCancellations', 'PreviousBookingsNotCanceled'],
    num_plain=['ArrivalDateYear', 'ArrivalDateWeekNumber', 'Adults', 'Children', 'Babies', 'TotalGuests'],
    binary=['IsRepeatedGuest', 'HasCompany'],
    category_low=['Meal', 'MarketSegment', 'DistributionChannel', 'ReservedRoomType', 'DepositType',
             'CustomerType', 'ArrivalDateMonth', 'ArrivalDayOfWeek'],
    category_high=['Country', 'Agent'])

Configuration['classification'] = dict(Configuration['regression'])
Configuration['classification']['raw'] = BASE + ['ADR']
Configuration['classification']['num_log'] = Configuration['regression']['num_log'] + ['ADR']

# Clustering only uses information that is known when the booking is made.
# Columns that describe what happened later, such as IsCanceled, ReservationStatus, AssignedRoomType,
# BookingChanges, RequiredCarParkingSpaces and TotalOfSpecialRequests, are left out to avoid leakage.
Configuration['clustering'] = dict(
    # These are the 12 source columns. The two Stays columns, Children, Babies and Company
    # are only used to build the engineered features TotalNights, HasKids and HasCompany.
    raw=['LeadTime', 'StaysInWeekendNights', 'StaysInWeekNights', 'Adults', 'Children', 'Babies',
         'ADR', 'IsRepeatedGuest', 'Company', 'MarketSegment', 'CustomerType', 'Meal'],
    # These are right skewed, so we apply log1p before scaling.
    num_log=['LeadTime', 'TotalNights', 'ADR'],
    num_plain=['Adults'],
    # Flags stay as 0/1. Scaling a rare flag would turn its 1s into very large values.
    binary=['IsRepeatedGuest', 'HasCompany', 'HasKids'],
    # DistributionChannel is left out because it mostly repeats MarketSegment.
    category_low=['MarketSegment', 'CustomerType', 'Meal'],
    # Country and Agent are left out because they have too many categories for distance based clustering.
    category_high=[],
    # Halves the one hot columns so the categories don't outweigh the numeric features.
    cat_weight=0.5,
    # ADR is capped at this quantile in get_clustering_data().
    adr_cap_quantile=0.995)


# Regression Model Split
def get_regression_split(df):
    df_reg = df[(df['ADR'] > 0) & (df['ADR'] < 5000)] #the df for regression must remove the columns that has ADR = 0 because it is the Regression main Focus to get the amount of ADR so if ADR = 0 (this is for particular cases only and not valid in regression) (in classification and clustering to make class it is the best) this may confuse the model
    X_reg, y_reg = df_reg[Configuration['regression']['raw']], df_reg['ADR']
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42)
    # print(Xr_train.shape, Xr_test.shape)
    return Xr_train, Xr_test, yr_train, yr_test


# Classification Model Split
def get_classification_split(df):
    X_classification, y_classification = df[Configuration['classification']['raw']], df['IsCanceled']
    Xclassification_train, Xclassification_test, yclassification_train, yclassification_test = train_test_split(
        X_classification, y_classification, test_size=0.2, random_state=42, stratify=y_classification)
    # print(Xclassification_train.shape, Xclassification_test.shape)
    return Xclassification_train, Xclassification_test, yclassification_train, yclassification_test


def get_classification_train_val_test(df, val_size=0.25):
    """Split into train / validation / test (60 / 20 / 20 by default), stratified on IsCanceled.

    The test part is the same 20% holdout that get_classification_split() returns.
    The validation part is carved out of the 80% training part, so it is used to
    compare settings and spot over/underfitting while the test part stays untouched.
    """
    X_train, X_test, y_train, y_test = get_classification_split(df)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=42, stratify=y_train)
    return X_train, X_val, X_test, y_train, y_val, y_test


# Clustering Model (No Split & No Target)
# Zero-guest bookings are already removed in load_clean_data().
def get_clustering_data(df, *, cap_adr=True):
    c = Configuration['clustering']
    X_clustering = df[c['raw']].copy()

    # 'Undefined' isn't a real segment, so we mark it as missing and let the pipeline's imputer fill it.
    X_clustering['MarketSegment'] = X_clustering['MarketSegment'].replace('Undefined', np.nan)

    if cap_adr:
        # Keep the existing behavior for callers that cap during data extraction.
        adr_cap = X_clustering['ADR'].quantile(c['adr_cap_quantile'])
        X_clustering['ADR'] = X_clustering['ADR'].clip(upper=adr_cap)
    return X_clustering


# Common Feature Engineering for all 3 models

def engineer_features(X):
    X = X.copy()
    if {'StaysInWeekendNights', 'StaysInWeekNights'} <= set(X.columns):
        X['TotalNights'] = X['StaysInWeekendNights'] + X['StaysInWeekNights']
    if {'Adults', 'Children', 'Babies'} <= set(X.columns):
        X['TotalGuests'] = X['Adults'] + X['Children'].fillna(0) + X['Babies']
        # Used by clustering in place of Children and Babies.
        X['HasKids'] = ((X['Children'].fillna(0) + X['Babies']) > 0).astype(int)
    if {'ArrivalDateYear', 'ArrivalDateMonth', 'ArrivalDateDayOfMonth'} <= set(X.columns):
        d = pd.to_datetime(X['ArrivalDateYear'].astype(str) + ' ' + X['ArrivalDateMonth'] + ' '
                           + X['ArrivalDateDayOfMonth'].astype(str), format='%Y %B %d')
        X['ArrivalDayOfWeek'] = d.dt.day_name()
    if 'Company' in X.columns:
        X['HasCompany'] = X['Company'].notna().astype(int)   # 94% null -> keep only "has company?"
    if 'Agent' in X.columns:
        X['Agent'] = X['Agent'].fillna('None').astype(str)    # ID treated as a category
    return X


# **Pipelining For Models**

# Regression Pipelining
def num_block(log, scale):
    steps = [('imputer', SimpleImputer(strategy='median'))]
    if log:
        steps.append(('log1p', FunctionTransformer(np.log1p, feature_names_out='one-to-one')))
    if scale:
        steps.append(('scaler', StandardScaler()))
    return Pipeline(steps)


def cat_block(high_card):
    enc = OneHotEncoder(handle_unknown='infrequent_if_exist',
                        min_frequency=50 if high_card else None,
                        sparse_output=False)          # dense output, needed later for PCA/LDA
    return Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', enc)])

def make_regression_pipeline(model, scale=True):
    c = Configuration['regression']
    prep = ColumnTransformer([
        ('num_log',   num_block(True, scale),  c['num_log']),
        ('num_plain', num_block(False, scale), c['num_plain']),
        ('binary',    'passthrough',           c['binary']),
        ('cat_low',   cat_block(False),        c['category_low']),
        ('cat_high',  cat_block(True),         c['category_high']),
    ], remainder='drop')

    pipe = Pipeline([('features', FunctionTransformer(engineer_features)),
                     ('prep', prep),
                     ('model', model)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


# Classification Pipelining

def make_classification_pipeline(model, scale=True, *, include_adr=True, include_deposit_type=True):
    c = Configuration['classification']
    num_log = c['num_log'] if include_adr else [name for name in c['num_log'] if name != 'ADR']
    category_low = c['category_low']
    if not include_deposit_type:
        category_low = [name for name in category_low if name != 'DepositType']
    prep = ColumnTransformer([
        ('num_log',   num_block(True, scale),  num_log),
        ('num_plain', num_block(False, scale), c['num_plain']),
        ('binary',    'passthrough',           c['binary']),
        ('cat_low',   cat_block(False),        category_low),
        ('cat_high',  cat_block(True),         c['category_high']),
    ], remainder='drop')

    return Pipeline([('features', FunctionTransformer(engineer_features)),
                     ('prep', prep),
                     ('model', model)])


# Clustering Pipelining
# Every feature is either scaled or a 0/1 flag, because K-Means compares bookings by distance.
# Everything is wrapped in one pipeline so new bookings get exactly the same preprocessing later.

class ClusteringADRCap(TransformerMixin, BaseEstimator):
    def __init__(self, quantile):
        self.quantile = quantile

    def fit(self, X, y=None):
        self.cap_ = X["ADR"].quantile(self.quantile)
        return self

    def transform(self, X):
        return X.assign(ADR=X["ADR"].clip(upper=self.cap_))


def make_clustering_pipeline(model, *, cap_adr=False):
    c = Configuration['clustering']
    prep = ColumnTransformer([
        ('num_log',   num_block(True, True),   c['num_log']),
        ('num_plain', num_block(False, True),  c['num_plain']),
        ('binary',    'passthrough',           c['binary']),
        ('cat',       cat_block(False),        c['category_low']),
    ], remainder='drop', transformer_weights={'cat': c['cat_weight']})

    steps = [('features', FunctionTransformer(engineer_features)), ('prep', prep), ('model', model)]
    if cap_adr:
        steps.insert(0, ('adr_cap', ClusteringADRCap(c['adr_cap_quantile'])))
    return Pipeline(steps)


if __name__ == "__main__":
    run_eda(load_clean_data())
