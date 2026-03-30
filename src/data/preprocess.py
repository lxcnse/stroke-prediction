import numpy as np
import pandas as pd
import os

def load_raw_data(filepath):

    print(f'Loading data from {filepath}...')
    return pd.read_csv(filepath)


def clean_and_encode(df):

    print('Preparing...')

    df = df.drop('id', axis=1)

    df['gender'] = df['gender'].replace('Other', 'Female')
    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

    df['work_type'] = df['work_type'].map({
    'children': 0,
    'Never_worked': 1,
    'Govt_job': 2,
    'Private': 3,
    'Self-employed': 4
    }).astype(int)

    df['ever_married'] = df['ever_married'].map({'Yes':1,'No':0}).astype(int)
    df['Residence_type'] = df['Residence_type'].map({'Urban': 1, 'Rural': 0}).astype(int)
    df = pd.get_dummies(data=df, columns=['smoking_status'], drop_first=True)


    df['bmi'] = df['bmi'].fillna(df['bmi'].median())

    return df



def save_processed_data(df, output_filepath):
    """Saves the clean dataset to the processed folder."""
    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
    df.to_csv(output_filepath, index=False)
    print(f"Processed data saved successfully to {output_filepath}")


if __name__ == '__main__':
    INPUT_PATH = "./data/raw/healthcare-dataset-stroke-data.csv"
    OUTPUT_PATH = "./data/processed/clean_stroke_data.csv"
    
    raw_df = load_raw_data(INPUT_PATH)
    clean_df = clean_and_encode(raw_df)
    save_processed_data(clean_df, OUTPUT_PATH)
