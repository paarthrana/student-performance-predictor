import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
def load_data(file_path):
    df=pd.read_csv(file_path)
    return df

def handle_missing_values(df):
    columns=[ "Parental_Education_Level",
        "Teacher_Quality",
        "Distance_from_Home"]
    
    for column in columns:
        df[column]=df[column].fillna(df[column].mode()[0])

    return df

def encode_features(df):
    ordinal_features = [
    "Parental_Involvement",
    "Access_to_Resources",
    "Motivation_Level",
    "Family_Income",
    "Teacher_Quality",
    "Parental_Education_Level",
    "Distance_from_Home"
    ]
    nominal_features = [
    "Gender",
    "School_Type",
    "Internet_Access",
    "Learning_Disabilities",
    "Extracurricular_Activities",
    "Peer_Influence"
    ]
    encoder=OrdinalEncoder()
    df[ordinal_features]=encoder.fit_transform(df[ordinal_features])
    df=pd.get_dummies(
        df,columns=nominal_features,
        drop_first=True
    )
    return df

def split_features_target(df):
    X=df.drop("Exam_Score",axis=1)
    y=df["Exam_Score"]

    return X,y



    