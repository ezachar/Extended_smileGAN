import pandas as pd 
import random

pd.options.mode.chained_assignment = None


def label_row_diagnosis(row):
    if row['Diagnosis_nearest_2.0'] == 'CN':
        return -1
    if row['Diagnosis_nearest_2.0'] == 'AD' or row['Diagnosis_nearest_2.0'] == 'MCI' or row['Diagnosis_nearest_2.0'] == 'Dementia':
        return 1
    
def label_row_sex(row):
    if row['Sex'] == 'F':
        return 0
    if row['Sex'] == 'M':
        return 1

def build_covariate_set(train_data_path, datasets_folder):
    # train_data_path = 'Datasets/Smile-GAN_traindata.csv'
    adni2_data = pd.read_csv(train_data_path)

    columns = ['Type', 'Type_time', 'participant_id', 'Date', 'Phase', 'Sex', 'Age', 'Diagnosis_nearest_2.0']
    first_col = {}

    for i, col in enumerate(adni2_data.columns):
        first_col[columns[i]] = [col]

    first_col_df = pd.DataFrame(first_col, index=[0])
    adni2_data.columns = columns

    new_adni2 = pd.concat([first_col_df, adni2_data[:]]).reset_index(drop=True)
    
    new_adni2.drop(new_adni2.index[new_adni2['participant_id'] == '002_S_5256'], inplace=True)
    new_adni2.drop(new_adni2.index[new_adni2['participant_id'] == '127_S_5228'], inplace=True)

    cov_data = new_adni2[['participant_id', 'Sex', 'Age', 'Diagnosis_nearest_2.0']]
    # Change diagnosis labels to numbers
    cov_data['diagnosis'] = cov_data.apply(lambda row: label_row_diagnosis(row), axis=1)
    # Change Sex labels to numbers F->0, M->1
    cov_data['Sex'] = cov_data.apply(lambda row: label_row_sex(row), axis=1)

    cov_data = cov_data.drop('Diagnosis_nearest_2.0', axis=1)
    cov_data.to_csv(f'{datasets_folder}/Covariate_from_train_data.csv', index=False)
    

def Adni2_dataset(all_data_path, train_data_path, datasets_folder):
    all_data = pd.read_csv(all_data_path)
    adni2_data = pd.read_csv(train_data_path)

    # Keep only ADNI2 data from all data
    all_data_new = all_data[all_data['Phase'].isin(['ADNI2', 'ADNIGO'])]
    all_data_new.reset_index(drop=True, inplace=True)

    # Remake of SmileGAN_traindata
    columns = ['Type', 'Type_time', 'PTID', 'Date', 'Phase', 'Sex', 'Age', 'Diagnosis_nearest_2.0']
    first_col = {}

    for i,col in enumerate(adni2_data.columns):
        first_col[columns[i]] = [col]

    first_col_df = pd.DataFrame(first_col, index=[0])
    adni2_data.columns = columns

    new_adni2 = pd.concat([first_col_df, adni2_data[:]]).reset_index(drop=True)

    diagnosis = all_data_new[['PTID', 'MRID', 'Date', 'Diagnosis_nearest_2.0']]
    final_adni = new_adni2[['PTID', 'Date']]

    # Same datetime format to make the inner join
    final_adni['Date'] = pd.to_datetime(final_adni['Date']).dt.date
    diagnosis['Date'] = pd.to_datetime(diagnosis['Date']).dt.date

    # Adni2
    fi = final_adni
    # All data
    di = diagnosis

    inner_join = di.merge(fi, how="inner", on=["PTID", "Date"])

    ### Removed 2 instances where diagnosis was not useful
    inner_join.drop(inner_join.index[inner_join['MRID'] == '002_S_5256_2013-07-15'], inplace=True)
    inner_join.drop(inner_join.index[inner_join['MRID'] == '127_S_5228_2013-06-24'], inplace=True)

    # Used to retrieve the indexes needed from all the data for training our model
    inner_join.to_csv(f'{datasets_folder}/SmileGAN_3D_training_data.csv', index=False) # previously Smile_inner

    al = all_data

    # Find the indexes of ADNI2 dataset
    indexes = al[al['MRID'].isin(inner_join['MRID'])].index

    return indexes 

# Keep indexes from all data that aren't in adni2 set
def Adni_testset(all_data_path, train_data_path, datasets_folder):
    all_data = pd.read_csv(all_data_path)
    all_data = all_data[['PTID', 'MRID', 'Date', 'Diagnosis_nearest_2.0', 'Age', 'Sex']] 

    indexes = Adni2_dataset(all_data_path, train_data_path, datasets_folder)
    # remove adni2 index subjects
    all_data.drop(indexes, axis=0, inplace=True) 
    # remove rows that dont have a diagnosis
    all_data = all_data[all_data['Diagnosis_nearest_2.0'].notna()]  
    # cast Date to datime type
    all_data['Date'] = pd.to_datetime(all_data['Date']) 
    # Keep unique PTIDs and only the first visit by date
    all_data = all_data[all_data.groupby('PTID')['Date'].transform('min') == all_data['Date']]
    data_ind = list(all_data.index) 
    # randon indexes to keep from test set
    num_to_select = 300 
    random.seed(42)
    keep_indexes = random.sample(data_ind, num_to_select) 
    keep_indexes = sorted(keep_indexes) 
    # create mask to keep selected indexes and build corresponding covariate data
    mask = all_data.index.isin(keep_indexes) 
    # select data
    selected_subjects = all_data.loc[mask, ["Diagnosis_nearest_2.0" ,"Sex", "Age"]] 
    # Change diagnosis labels to numbers
    selected_subjects['diagnosis'] = selected_subjects.apply(lambda row: label_row_diagnosis(row), axis=1) 
    selected_subjects = selected_subjects.drop('Diagnosis_nearest_2.0', axis=1)
    # Change Sex labels to numbers F->0, M->1
    selected_subjects['Sex'] = selected_subjects.apply(lambda row: label_row_sex(row), axis=1)
    # index of selected subjects from all data
    selected_indexes = selected_subjects.index 

    #save covariate data for test set 
    selected_subjects.to_csv(f"{datasets_folder}/Covariate_from_test_data.csv", index=False)

    return selected_indexes
     

def retrieve_patient_data(diagnosis_path):
    adni2_data = pd.read_csv(diagnosis_path) # Previously Smile_inner

    #Adds diagnosis column to adni2 
    adni2_data['diagnosis'] = adni2_data.apply(lambda row: label_row_diagnosis(row), axis=1)

    # Keep only rows where diagnosis = 1, meaning patient
    patient_adni = adni2_data[adni2_data['diagnosis'] == 1][['MRID', 'diagnosis']]

    return patient_adni
