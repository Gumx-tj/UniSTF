# Dataset
The dataset contains data on a variety of traffic activities in different spatio-temporal scenarios used in our research.

## Data Format
All data files are saved in .npy format. Each .npy file corresponds to a specific city at a specific spatio-temporal resolution (e.g., BJ15_30min_QHm.npy).

## Data Structure Overview

The loaded dictionary contains multiple key-value pairs. The keys are divided into two categories: Traffic Activity Types and Global Features (Time and POI).

### 1. Traffic Activity
- The keys of traffic activities follow the format [Domain name]_[ActivityType] (e.g., BJ15_30min_QHm_O).
- Data Organization Rule: Data from the same city and the same spatio-temporal resolution are saved within the same file. Different traffic activity types (e.g., trip production(O), trip attraction(D), Parking(P)) within that city are organized and distinguished by the ActivityType suffix in the keys. Different metrics for the same activity share the same suffix, making it easier to merge data.
- Value: A 3D array representing the single-channel indicators such as traffic volume and distance for that specific activity type.

### 2. Global Feature
- time_seq: The global time sequence labels corresponding to the time steps in the traffic activity data (e.g., timestamps, day of week).
- gd_poi: Points of interest (POIs) within the spatial grids of each city have been categorised into 11 categories.

## Data Integration
During model training/turning, the DataFactory.py script automatically scans the dictionary. It parses the key-value pairs, grouping multiple traffic activity metrics (such as _O, _D and _P) into single-domain data comprising variable channels with the same spatio-temporal context, and aligns them with the corresponding time_seq and gd_poi features.

## Data Availability

To clearly illustrate our data curation process and facilitate reproducibility, we provide a sample of the public dataset in this repository. 

### 1. Publicly Available Datasets
For the public datasets used in this study, users can directly download them from their original open-source platforms or repositories.

### 2. Restricted Datasets
Due to strict data privacy regulations and licensing agreements, certain proprietary datasets—such as those related to the **Shenzhen Metro and taxi operations**—cannot be publicly shared. 

### 3. Code for Data Processing
Despite the restrictions on raw data, we have open-sourced the complete data preprocessing pipeline (`DataFactory.py`) and provided the corresponding data structure documentation. This ensures that researchers can seamlessly apply our data formatting and preprocessing steps to their own local datasets to reproduce the methodology.
