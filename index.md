---
layout: default
title: DATA602 Final Project Report
---

# Housing Price Prediction for Austin, TX

Course Code and Name: DATA602 Principles of Data Science  
Fall 2026  
Instructor Name: Dr. Fardina Alam  
Group Project Name: Austin Housing Price Prediction  
URL to Final Tutorial:  
Group Members: Jedidiah Daleiden, Elliot Fomin, Hajime Inoue, Michael McDonald  
Date of Submission: December 8 2026  

# Contribution

Jedidiah:

Elliot:

Hajime:

Michael:

# Introduction

Our topic is predicting housing prices in Austin, TX. Austin, TX is a budding market for real estate in the US and being able to predict prices by determining which characteristics are most valuable can be used to maximize urban planning, economic development and public policy. Housing price prediction can also prove useful for socioeconomic research when used in conjunction with other datasets such as income distribution for Austin, TX.

# Data Curation

Our data is a dataset of 15,171 different houses within the Austin area listing 47 different features for those houses. The dataset includes both categorical and numerical features that we will use to aid in trying to find a relationship between the features and the target variable which is the list price 'latestPrice'.

[Link to the dataset](https://www.kaggle.com/datasets/ericpierce/austinhousingprices)

Now to transform the dataset to a suitable format for analysis we first import pandas and kagglehub in order to download the dataset. Following this download we convert it into a dataframe. There are also several packages that need to be imported for later use

```Python
import matplotlib.pyplot as plt
import scipy.stats as scipy
from scipy.stats import norm
import numpy as np
import os
from kagglehub import KaggleDatasetAdapter
from scipy import stats
from matplotlib.ticker import FuncFormatter
import seaborn as sns
```

```Python
import pandas as pd
import kagglehub

path = kagglehub.dataset_download(
    "ericpierce/austinhousingprices"
)

csv_path = os.path.join(path, 'austinHousingData.csv')
data_df = pd.read_csv(csv_path)
data_df.head()
```

|       zpid | city         | streetAddress         |   zipcode | description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |   latitude |   longitude |   propertyTaxRate |   garageSpaces | hasAssociation   | hasCooling   | hasGarage   | hasHeating   | hasSpa   | hasView   | homeType      |   parkingSpaces |   yearBuilt |   latestPrice |   numPriceChanges | latest_saledate   |   latest_salemonth |   latest_saleyear | latestPriceSource                               |   numOfPhotos |   numOfAccessibilityFeatures |   numOfAppliances |   numOfParkingFeatures |   numOfPatioAndPorchFeatures |   numOfSecurityFeatures |   numOfWaterfrontFeatures |   numOfWindowFeatures |   numOfCommunityFeatures |   lotSizeSqFt |   livingAreaSqFt |   numOfPrimarySchools |   numOfElementarySchools |   numOfMiddleSchools |   numOfHighSchools |   avgSchoolDistance |   avgSchoolRating |   avgSchoolSize |   MedianStudentsPerTeacher |   numOfBathrooms |   numOfBedrooms |   numOfStories | homeImage                                           |
|-----------:|:-------------|:----------------------|----------:|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------:|------------:|------------------:|---------------:|:-----------------|:-------------|:------------|:-------------|:---------|:----------|:--------------|----------------:|------------:|--------------:|------------------:|:------------------|-------------------:|------------------:|:------------------------------------------------|--------------:|-----------------------------:|------------------:|-----------------------:|-----------------------------:|------------------------:|--------------------------:|----------------------:|-------------------------:|--------------:|-----------------:|----------------------:|-------------------------:|---------------------:|-------------------:|--------------------:|------------------:|----------------:|---------------------------:|-----------------:|----------------:|---------------:|:----------------------------------------------------|
|  111373431 | pflugerville | 14424 Lake Victor Dr  |     78660 | 14424 Lake Victor Dr, Pflugerville, TX 78660 is a single family home that contains 2,601 sq ft and was built in 2012. It contains 4 bedrooms and 3 bathrooms.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |    30.4306 |    -97.6631 |              1.98 |              2 | True             | True         | True        | True         | False    | False     | Single Family |               2 |        2012 |        305000 |                 5 | 2019-09-02        |                  9 |              2019 | Coldwell Banker United, Realtors - South Austin |            39 |                            0 |                 5 |                      2 |                            1 |                       3 |                         0 |                     1 |                        0 |          6011 |             2601 |                     1 |                        0 |                    1 |                  1 |             1.26667 |           2.66667 |            1063 |                         14 |                3 |               4 |              2 | 111373431_ffce26843283d3365c11d81b8e6bdc6f-p_f.jpg  |
|            |              |                       |           |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |            |             |                   |                |                  |              |             |              |          |           |               |                 |             |               |                   |                   |                    |                   |                                                 |               |                              |                   |                        |                              |                         |                           |                       |                          |               |                  |                       |                          |                      |                    |                     |                   |                 |                            |                  |                 |                |                                                     |
|            |              |                       |           | The Zestimate for this house is $344,417. The Rent Zestimate for this home is $2,195/mo.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |            |             |                   |                |                  |              |             |              |          |           |               |                 |             |               |                   |                   |                    |                   |                                                 |               |                              |                   |                        |                              |                         |                           |                       |                          |               |                  |                       |                          |                      |                    |                     |                   |                 |                            |                  |                 |                |                                                     |
|  120900430 | pflugerville | 1104 Strickling Dr    |     78660 | Absolutely GORGEOUS 4 Bedroom home with 2 full baths located in the tucked away Pflugerville community The Lakes at Northtown. This home was recently updated with new carpets, new tile kitchen back splash, and fresh paint throughout the entire house. This charming abode is a MUST SEE if you're looking for an affordable home in the Austin area. Something very hard to come by in this market!  Only 14 miles from downtown, this home will accommodate downtown commuting as well as a work from home environment. This community is tucked away and yet only minutes from major retailers and shopping. Do not miss this opportunity!                                                                                                                                                                                                                                                                                                               |    30.4327 |    -97.6617 |              1.98 |              2 | True             | True         | True        | True         | False    | False     | Single Family |               2 |        2013 |        295000 |                 1 | 2020-10-13        |                 10 |              2020 | Agent Provided                                  |            29 |                            0 |                 1 |                      2 |                            0 |                       0 |                         0 |                     0 |                        0 |          6185 |             1768 |                     1 |                        0 |                    1 |                  1 |             1.4     |           2.66667 |            1063 |                         14 |                2 |               4 |              1 | 120900430_8255c127be8dcf0a1a18b7563d987088-p_f.jpg  |
| 2084491383 | pflugerville | 1408 Fort Dessau Rd   |     78660 | Under construction - estimated completion in August 2019.  The Pioneer features an expansive open floorplan, 3 spacious bedrooms, 2 bathrooms, and a stunning kitchen. Upon entering the Pioneer, you will pass through the impressive entry way. Keep walking, and you will pass the two private secondary bedrooms which both have large walk-in closets. The entryway leads you into the huge open family room and kitchen area with a huge island with granite counters.  Next to the kitchen is the dining room, conveniently separated from the main living area of the family room.  A large covered patio greets you as you walk out the back door into the backyard.  A private and spacious master suite is the cherry on top of this home and will provide a quiet place for you to relax after a long day.  This home is very close to the fantastic amenity center.  All of this in just 1472 sqft is a deal that you will find very hard to beat! |    30.4097 |    -97.6398 |              1.98 |              0 | True             | True         | False       | True         | False    | False     | Single Family |               0 |        2018 |        256125 |                 1 | 2019-07-31        |                  7 |              2019 | Agent Provided                                  |             2 |                            0 |                 4 |                      1 |                            0 |                       1 |                         0 |                     0 |                        0 |          7840 |             1478 |                     0 |                        2 |                    1 |                  1 |             1.2     |           3       |            1108 |                         14 |                2 |               3 |              1 | 2084491383_a2ad649e1a7a098111dcea084a11c855-p_f.jpg |
|  120901374 | pflugerville | 1025 Strickling Dr    |     78660 | Absolutely darling one story home in charming story book like The Lakes of Northtown! Built in 2013, this home has hardly been lived in and is just like new. It is perfect for someone looking for low maintenance living that is close to movies, shopping, groceries, and has quick access to the highways!                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |    30.4321 |    -97.6617 |              1.98 |              2 | True             | True         | True        | True         | False    | False     | Single Family |               2 |        2013 |        240000 |                 4 | 2018-08-08        |                  8 |              2018 | Agent Provided                                  |             9 |                            0 |                 0 |                      2 |                            0 |                       0 |                         0 |                     0 |                        0 |          6098 |             1678 |                     1 |                        0 |                    1 |                  1 |             1.4     |           2.66667 |            1063 |                         14 |                2 |               3 |              1 | 120901374_b469367a619da85b1f5ceb69b675d88e-p_f.jpg  |
|   60134862 | pflugerville | 15005 Donna Jane Loop |     78660 | Brimming with appeal & warm livability! Sleek & stylish home with modern finishes & amenities await you! Enjoy the open floor plan, gorgeous gourmet kitchen with center island, spacious living room, high ceiling, stay cozy by the fireplace in family room and so much more! Backyard - perfect for outdoor fun! This won't last!                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |    30.4374 |    -97.6569 |              1.98 |              0 | True             | True         | False       | True         | False    | False     | Single Family |               0 |        2002 |        239900 |                 3 | 2018-10-31        |                 10 |              2018 | Agent Provided                                  |            27 |                            0 |                 0 |                      1 |                            0 |                       0 |                         0 |                     0 |                        0 |          6708 |             2132 |                     1 |                        0 |                    1 |                  1 |             1.13333 |           4       |            1223 |                         14 |                3 |               3 |              2 | 60134862_b1a48a3df3f111e005bb913873e98ce2-p_f.jpg   |


And with that we're now ready for analysis!

# Exploratory Data Analysis

First we want to get an idea of the amount of rows and columns in the dataset, along with what the columns and data types are

```Python
data_df.shape
```
```text
(15171, 47)
```
```Python
data_df.columns
```
```text
Index(['zpid', 'city', 'streetAddress', 'zipcode', 'description', 'latitude',
       'longitude', 'propertyTaxRate', 'garageSpaces', 'hasAssociation',
       'hasCooling', 'hasGarage', 'hasHeating', 'hasSpa', 'hasView',
       'homeType', 'parkingSpaces', 'yearBuilt', 'latestPrice',
       'numPriceChanges', 'latest_saledate', 'latest_salemonth',
       'latest_saleyear', 'latestPriceSource', 'numOfPhotos',
       'numOfAccessibilityFeatures', 'numOfAppliances', 'numOfParkingFeatures',
       'numOfPatioAndPorchFeatures', 'numOfSecurityFeatures',
       'numOfWaterfrontFeatures', 'numOfWindowFeatures',
       'numOfCommunityFeatures', 'lotSizeSqFt', 'livingAreaSqFt',
       'numOfPrimarySchools', 'numOfElementarySchools', 'numOfMiddleSchools',
       'numOfHighSchools', 'avgSchoolDistance', 'avgSchoolRating',
       'avgSchoolSize', 'MedianStudentsPerTeacher', 'numOfBathrooms',
       'numOfBedrooms', 'numOfStories', 'homeImage'],
      dtype='object')
```
```Python
data_df.info()
```
```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 15171 entries, 0 to 15170
Data columns (total 47 columns):
     Column                      Non-Null Count  Dtype  
     
 0   zpid                        15171 non-null  int64  
 1   city                        15171 non-null  object 
 2   streetAddress               15171 non-null  object 
 3   zipcode                     15171 non-null  int64  
 4   description                 15169 non-null  object 
 5   latitude                    15171 non-null  float64
 6   longitude                   15171 non-null  float64
 7   propertyTaxRate             15171 non-null  float64
 8   garageSpaces                15171 non-null  int64  
 9   hasAssociation              15171 non-null  bool   
 10  hasCooling                  15171 non-null  bool   
 11  hasGarage                   15171 non-null  bool   
 12  hasHeating                  15171 non-null  bool   
 13  hasSpa                      15171 non-null  bool   
 14  hasView                     15171 non-null  bool   
 15  homeType                    15171 non-null  object 
 16  parkingSpaces               15171 non-null  int64  
 17  yearBuilt                   15171 non-null  int64  
 18  latestPrice                 15171 non-null  float64
 19  numPriceChanges             15171 non-null  int64  
 20  latest_saledate             15171 non-null  object 
 21  latest_salemonth            15171 non-null  int64  
 22  latest_saleyear             15171 non-null  int64  
 23  latestPriceSource           15171 non-null  object 
 24  numOfPhotos                 15171 non-null  int64  
 25  numOfAccessibilityFeatures  15171 non-null  int64  
 26  numOfAppliances             15171 non-null  int64  
 27  numOfParkingFeatures        15171 non-null  int64  
 28  numOfPatioAndPorchFeatures  15171 non-null  int64  
 29  numOfSecurityFeatures       15171 non-null  int64  
 30  numOfWaterfrontFeatures     15171 non-null  int64  
 31  numOfWindowFeatures         15171 non-null  int64  
 32  numOfCommunityFeatures      15171 non-null  int64  
 33  lotSizeSqFt                 15171 non-null  float64
 34  livingAreaSqFt              15171 non-null  float64
 35  numOfPrimarySchools         15171 non-null  int64  
 36  numOfElementarySchools      15171 non-null  int64  
 37  numOfMiddleSchools          15171 non-null  int64  
 38  numOfHighSchools            15171 non-null  int64  
 39  avgSchoolDistance           15171 non-null  float64
 40  avgSchoolRating             15171 non-null  float64
 41  avgSchoolSize               15171 non-null  int64  
 42  MedianStudentsPerTeacher    15171 non-null  int64  
 43  numOfBathrooms              15171 non-null  float64
 44  numOfBedrooms               15171 non-null  int64  
 45  numOfStories                15171 non-null  int64  
 46  homeImage                   15171 non-null  object 
dtypes: bool(6), float64(9), int64(25), object(7)
memory usage: 4.8+ MB
```
We can see above from info() that all the columns have 15171 values except for the description column which is missing two. This is however inconsequential to our analysis so we will neither remove or fill in these missing descriptions

We also check for duplicates, which there are none so nothing to be done
```Python
data_df.duplicated().sum()
```
```text
np.int64(0)
```

Now we use the describe() function in order to get descriptive statistics of the datatframe
```Python
data_df.describe()
```
| Statistic | zpid | zipcode | latitude | longitude | propertyTaxRate | garageSpaces | parkingSpaces | yearBuilt | latestPrice | numPriceChanges | ... | numOfElementarySchools | numOfMiddleSchools | numOfHighSchools | avgSchoolDistance | avgSchoolRating | avgSchoolSize | MedianStudentsPerTeacher | numOfBathrooms | numOfBedrooms | numOfStories |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| count | 1.517100e+04 | 15171.000000 | 15171.000000 | 15171.000000 | 15171.000000 | 15171.000000 | 15171.000000 | 15171.000000 | 1.517100e+04 | 15171.000000 | ... | 15171.000000 | 15171.000000 | 15171.000000 | 15171.000000 | 15171.000000 | 15171.000000 | 15171.000000 | 15171.000000 | 15171.000000 | 15171.000000 |
| mean | 1.044193e+08 | 78735.932964 | 30.291596 | -97.778532 | 1.994085 | 1.229187 | 1.224507 | 1988.554743 | 5.127677e+05 | 3.032892 | ... | 0.049173 | 1.035990 | 0.976798 | 1.838495 | 5.779912 | 1237.304660 | 14.857228 | 2.683010 | 3.440380 | 1.467273 |
| std | 3.179426e+08 | 18.893475 | 0.096973 | 0.084715 | 0.053102 | 1.352117 | 1.352732 | 21.579458 | 4.531853e+05 | 2.487392 | ... | 0.234937 | 0.263633 | 0.292043 | 1.068376 | 1.860276 | 326.513311 | 1.741857 | 1.054445 | 0.849942 | 0.523697 |
| min | 2.858495e+07 | 78617.000000 | 30.085030 | -98.022057 | 1.980000 | 0.000000 | 0.000000 | 1905.000000 | 5.500000e+03 | 1.000000 | ... | 0.000000 | 0.000000 | 0.000000 | 0.200000 | 2.333333 | 396.000000 | 10.000000 | 0.000000 | 0.000000 | 1.000000 |
| 25% | 2.941115e+07 | 78727.000000 | 30.203313 | -97.838009 | 1.980000 | 0.000000 | 0.000000 | 1974.000000 | 3.090000e+05 | 1.000000 | ... | 0.000000 | 1.000000 | 1.000000 | 1.100000 | 4.000000 | 966.000000 | 14.000000 | 2.000000 | 3.000000 | 1.000000 |
| 50% | 2.949441e+07 | 78739.000000 | 30.284416 | -97.769539 | 1.980000 | 1.000000 | 1.000000 | 1993.000000 | 4.050000e+05 | 2.000000 | ... | 0.000000 | 1.000000 | 1.000000 | 1.566667 | 5.778694 | 1287.000000 | 15.000000 | 3.000000 | 3.000000 | 1.000000 |
| 75% | 7.033762e+07 | 78749.000000 | 30.366585 | -97.717903 | 1.980000 | 2.000000 | 2.000000 | 2006.000000 | 5.750000e+05 | 4.000000 | ... | 0.000000 | 1.000000 | 1.000000 | 2.266667 | 7.000000 | 1496.000000 | 16.000000 | 3.000000 | 4.000000 | 2.000000 |
| max | 2.146313e+09 | 78759.000000 | 30.517323 | -97.569504 | 2.210000 | 22.000000 | 22.000000 | 2020.000000 | 1.350000e+07 | 23.000000 | ... | 2.000000 | 3.000000 | 2.000000 | 9.000000 | 9.500000 | 1913.000000 | 19.000000 | 27.000000 | 20.000000 | 4.000000 |


Next we get the average, median and standard deviation for listing price, bedroom number, bathroom number, and square footage by city.

```Python
data_df.groupby('city').agg({'latestPrice': ['mean', 'median', 'std'], 'livingAreaSqFt': ['mean', 'median', 'std'],
                             'numOfBedrooms': ['mean', 'median', 'std'], 'numOfBathrooms': ['mean', 'median', 'std']}).sort_values(by=('latestPrice', 'mean'), ascending=False)
```

| city             |   latestPrice_mean |   latestPrice_median |   latestPrice_std |   livingAreaSqFt_mean |   livingAreaSqFt_median |   livingAreaSqFt_std |   numOfBedrooms_mean |   numOfBedrooms_median |   numOfBedrooms_std |   numOfBathrooms_mean |   numOfBathrooms_median |   numOfBathrooms_std |
|:-----------------|-------------------:|---------------------:|------------------:|----------------------:|------------------------:|---------------------:|---------------------:|-----------------------:|--------------------:|----------------------:|------------------------:|---------------------:|
| west lake hills  |          1.425e+06 |            1.425e+06 |          459619   |               4437    |                  4437   |              236.174 |              5.5     |                    5.5 |            0.707107 |               4.5     |                    4.5  |             0.707107 |
| dripping springs |     891643         |       855000         |          153354   |               3908.8  |                  3349   |              987.719 |              4.6     |                    5   |            0.547723 |               3.8     |                    4    |             2.58844  |
| driftwood        |     753149         |       704995         |          184503   |               3642    |                  3651.5 |              303.242 |              4.16667 |                    4   |            0.389249 |               4.33333 |                    4    |             0.651339 |
| austin           |     514785         |       409000         |          454373   |               2209.98 |                  1977.5 |             1382.7   |              3.43988 |                    3   |            0.85131  |               2.68352 |                    3    |             1.05503  |
| road             |     479000         |       479000         |             nan   |               4098    |                  4098   |              nan     |              4       |                    4   |          nan        |               5       |                    5    |           nan        |
| manor            |     342782         |       331445         |          169845   |               2235.33 |                  2162   |              904.505 |              3.33333 |                    3   |            0.516398 |               2.83333 |                    2.5  |             1.7224   |
| manchaca         |     340453         |       329124         |           47638.8 |               1831    |                  1920   |              379.411 |              3.66667 |                    3   |            1.1547   |               2.66667 |                    3    |             0.57735  |
| pflugerville     |     285534         |       289700         |           35478.9 |               1993.81 |                  1828   |              481.377 |              3.44444 |                    3   |            0.557773 |               2.48611 |                    2.25 |             0.499802 |
| del valle        |     197036         |       199850         |           37858.2 |               1646.56 |                  1525.5 |              441.314 |              3.30233 |                    3   |            0.614908 |               2.30233 |                    2    |             0.575372 |

Now as a result of this we discover that there's a house that has its city listed as 'road' when the city is Austin. We update this and then recalulate the mean, median and standard deviation statistics

```Python
housing_df = data_df.copy()

# Clean the data by replacing 'road' with 'austin' in the 'city' column based on address location
housing_df.loc[housing_df['city'] == 'road', 'city'] = 'austin'

housing_df.groupby('city').agg({'latestPrice': ['mean', 'median', 'std'], 'livingAreaSqFt': ['mean', 'median', 'std'],
                             'numOfBedrooms': ['mean', 'median', 'std'], 'numOfBathrooms': ['mean', 'median', 'std']}).sort_values(by=('latestPrice', 'mean'), ascending=False)
```
| city             |   latestPrice_mean |   latestPrice_median |   latestPrice_std |   livingAreaSqFt_mean |   livingAreaSqFt_median |   livingAreaSqFt_std |   numOfBedrooms_mean |   numOfBedrooms_median |   numOfBedrooms_std |   numOfBathrooms_mean |   numOfBathrooms_median |   numOfBathrooms_std |
|:-----------------|-------------------:|---------------------:|------------------:|----------------------:|------------------------:|---------------------:|---------------------:|-----------------------:|--------------------:|----------------------:|------------------------:|---------------------:|
| west lake hills  |          1.425e+06 |            1.425e+06 |          459619   |               4437    |                  4437   |              236.174 |              5.5     |                    5.5 |            0.707107 |               4.5     |                    4.5  |             0.707107 |
| dripping springs |     891643         |       855000         |          153354   |               3908.8  |                  3349   |              987.719 |              4.6     |                    5   |            0.547723 |               3.8     |                    4    |             2.58844  |
| driftwood        |     753149         |       704995         |          184503   |               3642    |                  3651.5 |              303.242 |              4.16667 |                    4   |            0.389249 |               4.33333 |                    4    |             0.651339 |
| austin           |     514783         |       409000         |          454358   |               2210.11 |                  1978   |             1382.74  |              3.43992 |                    3   |            0.851294 |               2.68367 |                    3    |             1.05517  |
| manor            |     342782         |       331445         |          169845   |               2235.33 |                  2162   |              904.505 |              3.33333 |                    3   |            0.516398 |               2.83333 |                    2.5  |             1.7224   |
| manchaca         |     340453         |       329124         |           47638.8 |               1831    |                  1920   |              379.411 |              3.66667 |                    3   |            1.1547   |               2.66667 |                    3    |             0.57735  |
| pflugerville     |     285534         |       289700         |           35478.9 |               1993.81 |                  1828   |              481.377 |              3.44444 |                    3   |            0.557773 |               2.48611 |                    2.25 |             0.499802 |
| del valle        |     197036         |       199850         |           37858.2 |               1646.56 |                  1525.5 |              441.314 |              3.30233 |                    3   |            0.614908 |               2.30233 |                    2    |             0.575372 |


After this for good measure we look check to see which variables have the highest correlation with the list price in order to have an idea going forward of what features should be focused on

```Python
print("Top 10 Positive Correlations with latestPrice")
numeric_df = housing_df.select_dtypes(include=['number'])
correlations = numeric_df.corr()['latestPrice'].sort_values(ascending=False)
print(correlations.head(10))
print("Top 5 Negative Correlations with latestPrice")
print(correlations.tail(5))
```
```text 
Top 10 Positive Correlations with latestPrice  
latestPrice                 1.000000  
numOfBathrooms              0.504738  
livingAreaSqFt              0.467034  
numOfBedrooms               0.299839  
avgSchoolRating             0.293101  
numOfStories                0.200555  
MedianStudentsPerTeacher    0.198208  
garageSpaces                0.157443  
parkingSpaces               0.156811  
numOfElementarySchools      0.155988  
Name: latestPrice, dtype: float64

Top 5 Negative Correlations with latestPrice  
propertyTaxRate       -0.062179  
zipcode               -0.145946
numOfPrimarySchools   -0.170927  
longitude             -0.184079  
numOfHighSchools      -0.201821  
Name: latestPrice, dtype: float64  
```
## First Statistical Method

This section will do a Kruskal Wallis test. Our null hypothesis is that the distribution of house prices is the same across different zipcodes. The alternative hypothesis is that different zipcodes havve different distributions of home prices. We will conduct this test with a significance level of 0.05

First we filter for zipcodes with at least 100 data points
```Python
zipcode_counts = housing_df['zipcode'].value_counts()
valid_zipcodes = zipcode_counts[zipcode_counts >= 100].index
filtered_df = housing_df[housing_df['zipcode'].isin(valid_zipcodes)]

print(f"Original unique zipcodes: {housing_df['zipcode'].nunique()}")
print(f"Zipcodes with >= 100 houses: {len(valid_zipcodes)}")
print(f"Filtered dataset shape: {filtered_df.shape}\n")
```
```text
Original unique zipcodes: 48
Zipcodes with >= 100 houses: 37
Filtered dataset shape: (14934, 47)
```
Next we group the prices by their filtered zipcode and then conduct the Kruskal-Wallis H-test using these filtered groups

```Python
#Group the prices by filtered zipcode
filtered_groups = [group['latestPrice'].values for name, group in filtered_df.groupby('zipcode')]

#Kruskal-Wallis H-test
H_stat, p_val_kruskal = stats.kruskal(*filtered_groups)
print(f"H-statistic: {H_stat:.4f}")
print(f"p-value: {p_val_kruskal}")
if p_val_kruskal < 0.05:
    print("Result: Reject the null hypothesis. The distribution of prices is significantly different across the selected zipcodes.")
else:
    print("Result: Fail to reject the null hypothesis. There is no significant difference in price distributions across the selected zipcodes.")
```
```text
H-statistic: 8069.4955
p-value: 0.0
Result: Reject the null hypothesis. The distribution of prices is significantly different across the selected zipcodes.
```

We see that the P-value is so small that it is recorded as 0.0. This falls well below the significance level, meaning the null hypothesis is rejected and there is a statistically significant difference in the distributions of prices between the zipcodes.

However, all this tells us is that at least one zipcode has a different distribution than the rest of the zipcodes. A posthoc test is needed to see which zipcodes have different distributions. We will apply Dunn's posthoc test.

```Python
!pip install scikit-posthocs -q
import scikit_posthocs as sp

#Dunn's posthoc test:
posthoc_matrix = sp.posthoc_dunn(filtered_df, val_col='latestPrice', group_col='zipcode', p_adjust='bonferroni')

sig_differences = []
zipcodes = posthoc_matrix.columns

for i in range(len(zipcodes)):
    for j in range(i + 1, len(zipcodes)):
        p_val = posthoc_matrix.iloc[i, j]
        if p_val < 0.05:
            sig_differences.append((zipcodes[i], zipcodes[j], p_val))

print(f"Total comparisons: {len(zipcodes) * (len(zipcodes) - 1) / 2}")
print(f"Number of significantly different pairs (p < 0.05): {len(sig_differences)}")

sig_df = pd.DataFrame(sig_differences, columns=['Zipcode 1', 'Zipcode 2', 'Adjusted p-value'])
display(sig_df.sort_values('Adjusted p-value'))
```
Total comparisons: 666.0
Number of significantly different pairs (p < 0.05): 528
|   Zipcode 1 |   Zipcode 2 |   Adjusted p-value |
|------------:|------------:|-------------------:|
|       78704 |       78748 |       5.9272e-285  |
|       78704 |       78744 |       1.37351e-271 |
|       78704 |       78754 |       2.66611e-267 |
|       78731 |       78744 |       4.88296e-240 |
|       78731 |       78754 |       1.25272e-239 |
|       78704 |       78753 |       2.6558e-237  |
|       78731 |       78748 |       5.12888e-235 |
|       78703 |       78754 |       2.94455e-222 |
|       78703 |       78744 |       1.76102e-219 |
|       78731 |       78753 |       2.79892e-211 |
|       78704 |       78747 |       4.15211e-206 |
|       78703 |       78748 |       4.66675e-202 |
|       78730 |       78754 |       2.89782e-199 |
|       78703 |       78753 |       2.31736e-196 |
|       78730 |       78744 |       4.16675e-195 |
|       78746 |       78754 |       1.51561e-194 |
|       78704 |       78745 |       3.52043e-192 |
|       78744 |       78746 |       9.88593e-190 |
|       78731 |       78747 |       5.22504e-186 |
|       78703 |       78747 |       8.35219e-177 |
|       78732 |       78754 |       1.08581e-176 |
|       78730 |       78753 |       2.9596e-175  |
|       78732 |       78744 |       8.4661e-175  |
|       78735 |       78754 |       3.85733e-174 |
|       78730 |       78748 |       1.19003e-173 |
|       78746 |       78753 |       7.13715e-172 |
|       78739 |       78754 |       1.49504e-170 |
|       78735 |       78744 |       4.89033e-170 |
|       78739 |       78744 |       2.08263e-168 |
|       78746 |       78748 |       9.64417e-167 |
|       78732 |       78748 |       7.26862e-162 |
|       78731 |       78745 |       5.5555e-161  |
|       78730 |       78747 |       4.6448e-159  |
|       78746 |       78747 |       1.37122e-157 |
|       78704 |       78725 |       1.58203e-157 |
|       78739 |       78748 |       1.41599e-154 |
|       78703 |       78725 |       3.40119e-153 |
|       78733 |       78754 |       7.42825e-153 |
|       78725 |       78731 |       1.81583e-150 |
|       78737 |       78754 |       2.32809e-150 |
|       78735 |       78753 |       4.1375e-150  |
|       78732 |       78753 |       4.29979e-150 |
|       78735 |       78748 |       7.23434e-149 |
|       78704 |       78724 |       2.30572e-148 |
|       78733 |       78744 |       1.38968e-147 |
|       78737 |       78744 |       2.46859e-147 |
|       78725 |       78746 |       2.00779e-146 |
|       78703 |       78745 |       3.3703e-145  |
|       78739 |       78753 |       3.37857e-144 |
|       78725 |       78730 |       9.72941e-144 |
|       78703 |       78724 |       9.12935e-141 |
|       78704 |       78758 |       6.4691e-140  |
|       78750 |       78754 |       1.22376e-139 |
|       78724 |       78731 |       1.72016e-139 |
|       78744 |       78750 |       9.25714e-135 |
|       78735 |       78747 |       4.03419e-134 |
|       78724 |       78746 |       1.76773e-132 |
|       78754 |       78759 |       8.64512e-132 |
|       78733 |       78753 |       1.16128e-131 |
|       78704 |       78728 |       3.7295e-131  |
|       78737 |       78748 |       2.40184e-130 |
|       78724 |       78730 |       3.19338e-130 |
|       78732 |       78747 |       9.17743e-130 |
|       78744 |       78759 |       9.02197e-128 |
|       78731 |       78758 |       6.5811e-127  |
|       78703 |       78728 |       5.0976e-126  |
|       78730 |       78745 |       1.31947e-125 |
|       78703 |       78758 |       4.21419e-125 |
|       78737 |       78753 |       5.63317e-125 |
|       78739 |       78747 |       1.95277e-124 |
|       78733 |       78748 |       7.12925e-124 |
|       78745 |       78746 |       7.81607e-124 |
|       78728 |       78731 |       1.59959e-123 |
|       78754 |       78757 |       1.67395e-121 |
|       78725 |       78735 |       5.1987e-121  |
|       78704 |       78729 |       9.68672e-121 |
|       78728 |       78746 |       1.69818e-119 |
|       78733 |       78747 |       1.73067e-119 |
|       78750 |       78753 |       2.70892e-117 |
|       78744 |       78757 |       5.40244e-117 |
|       78728 |       78730 |       1.20197e-116 |
|       78725 |       78733 |       1.40959e-114 |
|       78746 |       78758 |       2.55769e-114 |
|       78703 |       78729 |       6.23621e-113 |
|       78730 |       78758 |       9.86649e-113 |
|       78748 |       78750 |       9.69247e-112 |
|       78729 |       78731 |       1.64339e-111 |
|       78725 |       78732 |       1.23037e-109 |
|       78704 |       78749 |       2.20361e-109 |
|       78753 |       78759 |       8.31374e-108 |
|       78748 |       78759 |       2.54098e-107 |
|       78737 |       78747 |       2.96814e-107 |
|       78724 |       78735 |       4.50291e-107 |
|       78725 |       78739 |       7.34062e-106 |
|       78729 |       78746 |       1.32751e-105 |
|       78747 |       78750 |       6.20871e-104 |
|       78729 |       78730 |       6.29416e-103 |
|       78735 |       78745 |       1.45511e-100 |
|       78704 |       78727 |       5.13276e-100 |
|       78724 |       78733 |       5.7156e-100  |
|       78732 |       78745 |       9.93325e-99  |
|       78753 |       78757 |       1.96175e-98  |
|       78725 |       78750 |       8.15816e-98  |
|       78724 |       78732 |       3.39329e-96  |
|       78702 |       78754 |       1.17096e-95  |
|       78748 |       78757 |       4.78732e-95  |
|       78731 |       78749 |       5.18489e-95  |
|       78728 |       78735 |       4.29033e-94  |
|       78725 |       78737 |       7.12208e-94  |
|       78703 |       78749 |       2.01826e-93  |
|       78703 |       78727 |       3.65145e-93  |
|       78739 |       78745 |       6.86062e-93  |
|       78747 |       78759 |       1.70552e-92  |
|       78724 |       78739 |       3.17477e-92  |
|       78727 |       78731 |       4.30109e-91  |
|       78702 |       78744 |       3.36707e-90  |
|       78735 |       78758 |       5.00839e-89  |
|       78728 |       78733 |       2.13491e-88  |
|       78727 |       78746 |       3.46026e-87  |
|       78754 |       78756 |       2.36852e-86  |
|       78733 |       78745 |       3.8432e-86   |
|       78747 |       78757 |       1.73722e-84  |
|       78746 |       78749 |       1.81367e-84  |
|       78703 |       78721 |       2.35576e-84  |
|       78725 |       78759 |       2.55346e-84  |
|       78727 |       78730 |       5.07461e-84  |
|       78704 |       78721 |       6.45363e-84  |
|       78724 |       78750 |       3.33284e-83  |
|       78728 |       78732 |       1.55418e-82  |
|       78721 |       78746 |       4.27786e-82  |
|       78730 |       78749 |       4.30625e-82  |
|       78733 |       78758 |       5.25243e-81  |
|       78744 |       78756 |       7.55241e-81  |
|       78729 |       78735 |       3.53662e-80  |
|       78724 |       78737 |       1.12772e-79  |
|       78721 |       78731 |       3.23195e-79  |
|       78732 |       78758 |       3.47785e-79  |
|       78725 |       78757 |       4.296e-79    |
|       78728 |       78739 |       8.03859e-79  |
|       78721 |       78730 |       6.09884e-78  |
|       78703 |       78741 |       1.03021e-75  |
|       78702 |       78753 |       1.53698e-75  |
|       78741 |       78746 |       5.44101e-75  |
|       78739 |       78758 |       7.22308e-75  |
|       78729 |       78733 |       2.00467e-74  |
|       78737 |       78745 |       2.90634e-74  |
|       78704 |       78741 |       4.80665e-73  |
|       78726 |       78754 |       5.45304e-73  |
|       78725 |       78756 |       5.9168e-72   |
|       78728 |       78750 |       1.14901e-71  |
|       78753 |       78756 |       2.07051e-71  |
|       78751 |       78754 |       3.24109e-71  |
|       78717 |       78754 |       8.29109e-71  |
|       78730 |       78741 |       1.81102e-70  |
|       78723 |       78754 |       2.51227e-70  |
|       78745 |       78750 |       2.83514e-70  |
|       78724 |       78759 |       1.00057e-69  |
|       78731 |       78741 |       1.11679e-69  |
|       78704 |       78723 |       1.74544e-69  |
|       78729 |       78732 |       8.40666e-69  |
|       78726 |       78744 |       1.76083e-67  |
|       78728 |       78737 |       3.59192e-67  |
|       78703 |       78723 |       9.38517e-67  |
|       78702 |       78725 |       2.16315e-66  |
|       78702 |       78748 |       2.48261e-66  |
|       78746 |       78752 |       6.96649e-66  |
|       78744 |       78751 |       9.64059e-66  |
|       78702 |       78747 |       3.57606e-65  |
|       78717 |       78744 |       3.6411e-65   |
|       78747 |       78756 |       3.9334e-65   |
|       78729 |       78739 |       5.4215e-65   |
|       78723 |       78744 |       1.05696e-64  |
|       78724 |       78757 |       2.32048e-64  |
|       78703 |       78752 |       2.75266e-64  |
|       78750 |       78758 |       3.03801e-64  |
|       78723 |       78746 |       9.10288e-64  |
|       78704 |       78717 |       2.73967e-63  |
|       78723 |       78731 |       1.14315e-62  |
|       78703 |       78717 |       2.16365e-62  |
|       78727 |       78735 |       7.19921e-62  |
|       78737 |       78758 |       2.38992e-61  |
|       78730 |       78752 |       5.80704e-61  |
|       78717 |       78746 |       2.49245e-60  |
|       78749 |       78754 |       2.85559e-60  |
|       78748 |       78756 |       8.05788e-60  |
|       78723 |       78730 |       1.05681e-59  |
|       78725 |       78726 |       3.02341e-59  |
|       78735 |       78749 |       5.12851e-59  |
|       78704 |       78752 |       9.35165e-59  |
|       78745 |       78759 |       1.02092e-58  |
|       78728 |       78759 |       3.68136e-58  |
|       78725 |       78751 |       4.00928e-58  |
|       78726 |       78753 |       4.22326e-58  |
|       78724 |       78756 |       6.85464e-58  |
|       78729 |       78750 |       1.05822e-57  |
|       78717 |       78731 |       1.43178e-57  |
|       78721 |       78735 |       1.43623e-57  |
|       78727 |       78733 |       1.52853e-57  |
|       78731 |       78752 |       2.49609e-57  |
|       78751 |       78753 |       1.39511e-56  |
|       78717 |       78730 |       4.84869e-56  |
|       78721 |       78733 |       2.43453e-55  |
|       78744 |       78749 |       1.26629e-54  |
|       78733 |       78749 |       2.32427e-53  |
|       78728 |       78757 |       2.38514e-53  |
|       78729 |       78737 |       3.70305e-53  |
|       78717 |       78753 |       3.50177e-52  |
|       78726 |       78747 |       5.47723e-52  |
|       78702 |       78724 |       1.21387e-51  |
|       78723 |       78753 |       1.61277e-51  |
|       78735 |       78741 |       3.42738e-51  |
|       78758 |       78759 |       8.43081e-51  |
|       78745 |       78757 |       9.48478e-51  |
|       78747 |       78751 |       1.20483e-50  |
|       78728 |       78756 |       5.47067e-50  |
|       78733 |       78741 |       5.75536e-50  |
|       78727 |       78732 |       6.12806e-50  |
|       78717 |       78725 |       2.11367e-48  |
|       78732 |       78749 |       4.59739e-48  |
|       78723 |       78725 |       1.52296e-47  |
|       78736 |       78746 |       6.93639e-47  |
|       78726 |       78748 |       1.61345e-46  |
|       78727 |       78739 |       2.18681e-46  |
|       78724 |       78726 |       2.14499e-45  |
|       78757 |       78758 |       2.74384e-45  |
|       78721 |       78732 |       4.22436e-45  |
|       78748 |       78751 |       4.93161e-45  |
|       78724 |       78751 |       2.30498e-44  |
|       78733 |       78752 |       3.32931e-44  |
|       78729 |       78759 |       3.37433e-44  |
|       78703 |       78736 |       3.94374e-44  |
|       78739 |       78749 |       4.91949e-44  |
|       78735 |       78752 |       5.2066e-44   |
|       78717 |       78747 |       1.37653e-43  |
|       78723 |       78747 |       8.37121e-43  |
|       78702 |       78728 |       3.564e-42    |
|       78721 |       78739 |       3.58732e-42  |
|       78730 |       78736 |       6.20898e-42  |
|       78749 |       78753 |       8.28745e-42  |
|       78717 |       78748 |       1.79024e-41  |
|       78727 |       78750 |       4.53445e-41  |
|       78723 |       78748 |       6.05261e-41  |
|       78756 |       78758 |       1.35046e-40  |
|       78725 |       78749 |       1.39123e-39  |
|       78721 |       78750 |       1.56941e-39  |
|       78729 |       78757 |       1.58562e-39  |
|       78723 |       78735 |       3.31762e-39  |
|       78732 |       78741 |       7.98902e-39  |
|       78745 |       78756 |       1.36327e-38  |
|       78729 |       78756 |       5.1525e-38   |
|       78726 |       78728 |       6.58467e-38  |
|       78704 |       78736 |       1.1333e-37   |
|       78722 |       78754 |       1.4546e-37   |
|       78723 |       78733 |       2.33191e-37  |
|       78731 |       78736 |       4.13575e-37  |
|       78728 |       78751 |       5.26378e-37  |
|       78749 |       78750 |       1.06456e-36  |
|       78739 |       78741 |       3.31176e-36  |
|       78717 |       78735 |       3.87527e-36  |
|       78727 |       78737 |       1.41665e-35  |
|       78702 |       78746 |       3.72305e-35  |
|       78717 |       78733 |       7.68967e-35  |
|       78722 |       78725 |       8.11289e-35  |
|       78741 |       78750 |       9.47829e-35  |
|       78745 |       78754 |       1.35401e-34  |
|       78717 |       78724 |       4.37786e-34  |
|       78747 |       78749 |       1.17744e-33  |
|       78722 |       78744 |       1.87477e-33  |
|       78702 |       78745 |       2.02804e-33  |
|       78721 |       78737 |       2.87643e-33  |
|       78723 |       78724 |       3.15949e-33  |
|       78727 |       78754 |       3.93593e-33  |
|       78702 |       78758 |       6.19553e-33  |
|       78702 |       78703 |       7.26326e-33  |
|       78746 |       78757 |       1.33848e-32  |
|       78732 |       78752 |       2.06727e-32  |
|       78737 |       78749 |       7.24871e-32  |
|       78748 |       78749 |       6.28498e-31  |
|       78746 |       78759 |       1.41342e-30  |
|       78703 |       78757 |       2.19212e-30  |
|       78750 |       78752 |       2.5138e-30   |
|       78739 |       78752 |       2.602e-30    |
|       78702 |       78730 |       3.55469e-30  |
|       78702 |       78729 |       3.93968e-29  |
|       78744 |       78745 |       5.50761e-29  |
|       78726 |       78758 |       1.28675e-28  |
|       78722 |       78753 |       2.06598e-28  |
|       78737 |       78741 |       2.67267e-28  |
|       78733 |       78736 |       2.73128e-28  |
|       78703 |       78759 |       3.37622e-28  |
|       78727 |       78744 |       6.57918e-28  |
|       78727 |       78759 |       7.89462e-28  |
|       78751 |       78758 |       9.31824e-28  |
|       78730 |       78757 |       1.28671e-27  |
|       78721 |       78756 |       1.8428e-27   |
|       78735 |       78736 |       3.53126e-27  |
|       78721 |       78759 |       5.47197e-27  |
|       78702 |       78704 |       5.68704e-27  |
|       78736 |       78754 |       9.30111e-27  |
|       78723 |       78732 |       1.04209e-26  |
|       78737 |       78746 |       1.62545e-26  |
|       78726 |       78729 |       1.91233e-26  |
|       78726 |       78745 |       3.06789e-26  |
|       78727 |       78756 |       4.04583e-26  |
|       78717 |       78728 |       4.55282e-26  |
|       78702 |       78731 |       8.30663e-26  |
|       78729 |       78751 |       1.12309e-25  |
|       78730 |       78759 |       1.35396e-25  |
|       78724 |       78749 |       1.35468e-25  |
|       78722 |       78747 |       1.54087e-25  |
|       78725 |       78727 |       1.91991e-25  |
|       78745 |       78751 |       2.72291e-25  |
|       78723 |       78728 |       3.15895e-25  |
|       78741 |       78756 |       7.81659e-25  |
|       78704 |       78757 |       1.12928e-24  |
|       78725 |       78736 |       3.85106e-24  |
|       78722 |       78724 |       4.65547e-24  |
|       78737 |       78752 |       5.49683e-24  |
|       78727 |       78757 |       6.14527e-24  |
|       78723 |       78739 |       7.76583e-24  |
|       78721 |       78757 |       8.73858e-24  |
|       78703 |       78737 |       9.33688e-24  |
|       78717 |       78732 |       1.0902e-23   |
|       78725 |       78745 |       1.49105e-23  |
|       78731 |       78757 |       2.45179e-23  |
|       78752 |       78756 |       2.49942e-23  |
|       78749 |       78759 |       2.91963e-23  |
|       78741 |       78759 |       7.63301e-23  |
|       78736 |       78744 |       1.33202e-22  |
|       78704 |       78759 |       2.6163e-22   |
|       78723 |       78750 |       5.48729e-22  |
|       78730 |       78737 |       1.46085e-21  |
|       78749 |       78756 |       2.22361e-21  |
|       78731 |       78759 |       3.97068e-21  |
|       78717 |       78739 |       5.0791e-21   |
|       78727 |       78753 |       2.27293e-20  |
|       78741 |       78757 |       4.48554e-20  |
|       78717 |       78750 |       7.61494e-20  |
|       78739 |       78746 |       7.73006e-20  |
|       78752 |       78759 |       1.0355e-19   |
|       78745 |       78753 |       1.13704e-19  |
|       78722 |       78748 |       1.41999e-19  |
|       78722 |       78728 |       1.98482e-19  |
|       78749 |       78757 |       4.29247e-19  |
|       78721 |       78754 |       8.86045e-19  |
|       78741 |       78754 |       1.2237e-18   |
|       78728 |       78749 |       2.69304e-18  |
|       78732 |       78746 |       7.03355e-18  |
|       78746 |       78751 |       1.12381e-17  |
|       78736 |       78753 |       1.25634e-17  |
|       78726 |       78746 |       1.27193e-17  |
|       78752 |       78757 |       1.56509e-17  |
|       78722 |       78746 |       1.80348e-17  |
|       78704 |       78737 |       1.8703e-17   |
|       78721 |       78726 |       2.7768e-17   |
|       78702 |       78721 |       5.52888e-17  |
|       78732 |       78736 |       6.44003e-17  |
|       78725 |       78741 |       6.83699e-17  |
|       78721 |       78751 |       9.56357e-17  |
|       78721 |       78725 |       1.0352e-16   |
|       78731 |       78737 |       1.10648e-16  |
|       78717 |       78758 |       1.15585e-16  |
|       78703 |       78739 |       1.90482e-16  |
|       78702 |       78733 |       2.25047e-16  |
|       78736 |       78750 |       2.6548e-16   |
|       78727 |       78747 |       3.59974e-16  |
|       78702 |       78727 |       7.44373e-16  |
|       78723 |       78758 |       7.93145e-16  |
|       78726 |       78727 |       1.26417e-15  |
|       78723 |       78737 |       1.64422e-15  |
|       78736 |       78739 |       2.53855e-15  |
|       78726 |       78741 |       3.53529e-15  |
|       78702 |       78735 |       3.93543e-15  |
|       78730 |       78739 |       4.54373e-15  |
|       78727 |       78751 |       4.68237e-15  |
|       78754 |       78758 |       6.04723e-15  |
|       78736 |       78747 |       6.24557e-15  |
|       78741 |       78751 |       1.05246e-14  |
|       78721 |       78744 |       1.06153e-14  |
|       78741 |       78744 |       1.10122e-14  |
|       78717 |       78745 |       1.16816e-14  |
|       78745 |       78747 |       1.49e-14     |
|       78726 |       78752 |       1.98618e-14  |
|       78717 |       78729 |       2.06114e-14  |
|       78703 |       78732 |       2.35043e-14  |
|       78702 |       78741 |       2.87803e-14  |
|       78751 |       78752 |       5.01604e-14  |
|       78703 |       78751 |       5.13889e-14  |
|       78703 |       78722 |       5.50011e-14  |
|       78703 |       78726 |       5.85318e-14  |
|       78733 |       78757 |       5.9118e-14   |
|       78724 |       78736 |       7.68117e-14  |
|       78723 |       78745 |       8.55401e-14  |
|       78722 |       78730 |       8.85769e-14  |
|       78723 |       78756 |       1.10516e-13  |
|       78723 |       78729 |       1.29096e-13  |
|       78724 |       78727 |       1.35707e-13  |
|       78730 |       78751 |       1.4756e-13   |
|       78726 |       78730 |       1.71358e-13  |
|       78717 |       78737 |       2.40157e-13  |
|       78729 |       78754 |       2.81336e-13  |
|       78748 |       78754 |       3.03539e-13  |
|       78730 |       78732 |       3.3148e-13   |
|       78725 |       78758 |       4.94843e-13  |
|       78702 |       78752 |       5.84573e-13  |
|       78736 |       78756 |       1.05557e-12  |
|       78735 |       78757 |       1.2212e-12   |
|       78717 |       78756 |       1.50024e-12  |
|       78733 |       78759 |       2.00411e-12  |
|       78746 |       78750 |       2.57777e-12  |
|       78722 |       78758 |       2.83276e-12  |
|       78725 |       78729 |       3.77436e-12  |
|       78725 |       78752 |       5.96717e-12  |
|       78752 |       78754 |       9.3042e-12   |
|       78722 |       78729 |       1.36808e-11  |
|       78724 |       78745 |       2.44452e-11  |
|       78726 |       78749 |       3.30648e-11  |
|       78735 |       78759 |       5.21097e-11  |
|       78702 |       78749 |       5.96437e-11  |
|       78744 |       78758 |       7.69773e-11  |
|       78749 |       78751 |       1.06685e-10  |
|       78736 |       78737 |       1.11257e-10  |
|       78725 |       78748 |       1.50228e-10  |
|       78723 |       78759 |       2.96542e-10  |
|       78741 |       78753 |       3.04423e-10  |
|       78721 |       78753 |       4.55465e-10  |
|       78727 |       78748 |       9.39512e-10  |
|       78728 |       78736 |       9.71023e-10  |
|       78704 |       78739 |       1.07494e-09  |
|       78731 |       78739 |       1.09172e-09  |
|       78733 |       78737 |       1.50778e-09  |
|       78722 |       78745 |       1.68382e-09  |
|       78729 |       78744 |       1.70865e-09  |
|       78749 |       78758 |       3.39047e-09  |
|       78722 |       78731 |       3.45932e-09  |
|       78736 |       78748 |       3.56976e-09  |
|       78744 |       78748 |       9.70563e-09  |
|       78744 |       78752 |       9.90413e-09  |
|       78704 |       78722 |       1.07396e-08  |
|       78703 |       78750 |       1.17316e-08  |
|       78727 |       78728 |       1.20576e-08  |
|       78717 |       78759 |       1.34175e-08  |
|       78731 |       78751 |       1.54926e-08  |
|       78726 |       78731 |       1.84125e-08  |
|       78730 |       78750 |       2.78357e-08  |
|       78745 |       78748 |       3.08213e-08  |
|       78704 |       78751 |       4.46763e-08  |
|       78704 |       78726 |       5.29097e-08  |
|       78741 |       78747 |       5.29706e-08  |
|       78735 |       78737 |       5.87192e-08  |
|       78723 |       78757 |       8.05392e-08  |
|       78731 |       78732 |       8.53009e-08  |
|       78736 |       78759 |       8.57675e-08  |
|       78721 |       78747 |       9.68473e-08  |
|       78729 |       78749 |       1.15795e-07  |
|       78704 |       78732 |       1.25585e-07  |
|       78722 |       78733 |       1.51901e-07  |
|       78724 |       78741 |       1.68893e-07  |
|       78721 |       78724 |       3.48333e-07  |
|       78721 |       78722 |       6.13419e-07  |
|       78717 |       78757 |       2.03026e-06  |
|       78745 |       78749 |       2.03673e-06  |
|       78736 |       78757 |       2.16261e-06  |
|       78746 |       78756 |       2.27162e-06  |
|       78753 |       78758 |       2.36718e-06  |
|       78728 |       78745 |       2.62719e-06  |
|       78722 |       78752 |       2.65989e-06  |
|       78733 |       78751 |       2.66045e-06  |
|       78726 |       78733 |       3.25588e-06  |
|       78717 |       78721 |       3.33676e-06  |
|       78722 |       78741 |       5.36156e-06  |
|       78722 |       78735 |       5.51231e-06  |
|       78752 |       78753 |       1.03193e-05  |
|       78726 |       78736 |       1.07279e-05  |
|       78721 |       78723 |       1.39419e-05  |
|       78729 |       78753 |       1.58199e-05  |
|       78736 |       78751 |       1.86901e-05  |
|       78733 |       78739 |       2.166e-05    |
|       78702 |       78732 |       2.34701e-05  |
|       78702 |       78750 |       2.48641e-05  |
|       78723 |       78726 |       2.54464e-05  |
|       78722 |       78727 |       2.85623e-05  |
|       78723 |       78751 |       5.25846e-05  |
|       78717 |       78752 |       0.000110147  |
|       78717 |       78741 |       0.000110446  |
|       78735 |       78751 |       0.000113509  |
|       78726 |       78735 |       0.000139159  |
|       78735 |       78746 |       0.000151112  |
|       78717 |       78726 |       0.000155879  |
|       78704 |       78746 |       0.000188383  |
|       78724 |       78752 |       0.000227837  |
|       78717 |       78727 |       0.000238216  |
|       78747 |       78752 |       0.000278664  |
|       78732 |       78733 |       0.000292633  |
|       78747 |       78758 |       0.000295433  |
|       78717 |       78751 |       0.000301965  |
|       78723 |       78752 |       0.000348257  |
|       78728 |       78741 |       0.000374015  |
|       78723 |       78741 |       0.000398242  |
|       78702 |       78739 |       0.00048859   |
|       78724 |       78758 |       0.000529966  |
|       78748 |       78753 |       0.000792188  |
|       78721 |       78728 |       0.000825303  |
|       78723 |       78727 |       0.00101533   |
|       78702 |       78756 |       0.00105309   |
|       78702 |       78736 |       0.0010573    |
|       78729 |       78747 |       0.00107857   |
|       78735 |       78739 |       0.00113013   |
|       78724 |       78729 |       0.00133184   |
|       78736 |       78758 |       0.00147625   |
|       78730 |       78756 |       0.00149266   |
|       78703 |       78756 |       0.00175723   |
|       78702 |       78723 |       0.00189015   |
|       78731 |       78750 |       0.00198594   |
|       78750 |       78757 |       0.00237529   |
|       78729 |       78736 |       0.00347372   |
|       78732 |       78757 |       0.0035406    |
|       78725 |       78728 |       0.00429971   |
|       78731 |       78746 |       0.00498092   |
|       78704 |       78750 |       0.00629517   |
|       78741 |       78748 |       0.00717672   |
|       78722 |       78749 |       0.0142471    |
|       78702 |       78717 |       0.0144846    |
|       78732 |       78735 |       0.0146171    |
|       78721 |       78748 |       0.0157036    |
|       78725 |       78747 |       0.0216729    |
|       78750 |       78759 |       0.026477     |
|       78756 |       78757 |       0.0310617    |

According to the posthoc test, out of the 666 possible comparisons between any two different zipcodes, 528 of them have statistically significant differences in price distributions. The most significant difference can be seen between zipcodes 78704 and 78748, which have a p-value of 5.9e-285

Next we create a visualization for the two zipcodes with the most significant difference
```Python
zip_04 = housing_df[housing_df['zipcode'] == 78704]['latestPrice']
zip_48 = housing_df[housing_df['zipcode'] == 78748]['latestPrice']

plt.figure(figsize=(12, 6))
sns.histplot(zip_04, label='78704', kde=True, color='skyblue', stat="density", alpha=0.6)
sns.histplot(zip_48, label='78748', kde=True, color='salmon', stat="density", alpha=0.6)

plt.title('Comparison of Housing Price Distributions (78704 vs 78748)', fontsize=14)
plt.xlabel('Latest Price ($)', fontsize=12)
plt.ylabel('Density', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.xlim(0, 2500000)
plt.show()

print("=== Descriptive Statistics for Zipcode 78704 ===")
print(zip_04.describe().apply(lambda x: f"{x:.2f}"))

print("=== Descriptive Statistics for Zipcode 78748 ===")
print(zip_48.describe().apply(lambda x: f"{x:.2f}"))
```
![Zipcode Distribution](images/zipcode_distribution%20stat%20test%201.png)
```text
 === Descriptive Statistics for Zipcode 78704 ===
count        706.00
mean      839770.92
std       458780.98
min         7500.00
25%       535875.00
50%       699875.00
75%       999675.00
max      3450000.00
Name: latestPrice, dtype: object
=== Descriptive Statistics for Zipcode 78748 ===
count      1144.00
mean     323004.39
std       86320.91
min       97500.00
25%      269975.00
50%      313500.00
75%      360000.00
max      790000.00
Name: latestPrice, dtype: object
```
## Second Statistical Method

For this test we will be doing Spearman rank correlation. Our null hypothesis is that there is no monotonic association between house age and listing price. Our alternative hypothesis is that there is no monotonic association between house age and listing price. We will be conducting this test with a significance level of 0.05

First we create an age column using the year built values subtracted from 2021 which is when the data was scrapped. After that we check to see if here are any rows with missing values

```Python
d = housing_df[["yearBuilt", "latest_saleyear", "latestPrice"]].copy()
# 2021 is when this data for this dataset was scraped
d["age"] = 2021 - d["yearBuilt"]

n_before = len(d)
d = d.dropna()
d = d[(d["yearBuilt"] > 1800) & (d["age"] >= 0) & (d["latestPrice"] > 0)]
print(f"Rows used: {len(d):,} (dropped {n_before - len(d):,} invalid/missing)")
```
```text
Rows used: 15,171 (dropped 0 invalid/missing)
```
With no missing values we can then do Spearman rank and also calculate the confidence interval for that value

```Python
alpha = 0.05

rho, p = stats.spearmanr(d["age"], d["latestPrice"])
n = len(d)

# Bootstrap 95% CI for rho
rng = np.random.default_rng(42)
boot = []
for _ in range(1000):
    idx = rng.integers(0, n, n)
    boot.append(stats.spearmanr(d["age"].values[idx], d["latestPrice"].values[idx])[0])
ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

print(f"Spearman rho:  {rho:.3f}")
print(f"number of listings: {n:,}")
print(f"95% Confidence Interval for rho: [{ci_lo:.3f}, {ci_hi:.3f}]")
print(f"p-value: {p:.10f}")
```
```text
Spearman rho:  -0.044  
number of listings: 15,171  
95% Confidence Interval for rho: [-0.060, -0.027]  
p-value: 0.0000000794  
```
So here we see a rho value of -0.044. Spearman rank coefficient ranges from -1 to 1, with 0 representing no monotonic association, 1 meaning price goes up with age and -1 meaning price goes down with age. Having a rho of -0.044 means there is a very weak negative correlation between age and price.

The confidence interval shows us the plausible values for the true correlation with a lower bound of -0.060 and an upper bound of -0.027. Meaning if repeatedly sampling 95% of intervals woiuld contain the true population correlation.

However, despite the Spearman rank test showing a very weak association the p-value was far beneath the alpha of 0.05 which means we reject the null hypothesis and conclude that there is a statistically significant correlation between house age and listing price. The association itself is just very weak.

```Python
age_rank = stats.rankdata(d["age"])
price_rank = stats.rankdata(d["latestPrice"])


# Figure 1: Raw data
y_max = 2_000_000

fig1, ax = plt.subplots(figsize=(8, 6))
ax.scatter(d["age"], d["latestPrice"], alpha=0.15, s=8, color="steelblue")
ax.set_ylim(0, y_max)
ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x/1000:,.0f}K"))
ax.set_xlabel("House age (years)")
ax.set_ylabel("Listing price (thousands of USD)")
ax.set_title("House Age vs Listing Price (Austin, TX)")
plt.tight_layout()
plt.show()

n_hidden = (d["latestPrice"] > y_max).sum()
print(f"{n_hidden:,} of {len(d):,} listings are above ${y_max:,} and not shown")
```

![House_Age_vs_Price](images/house_age_vs_price_stat_test2)
189 of 15,171 listings are above $2,000,000 and not shown

So here we see that the majority of listing prices fall below $2,000,000

The heaviest concentration of homes is less than 80 years old and priced under $1,000,000. We can also observe the slight negative trend, where there are fewer higher-priced older homes compared to newer homes.

```Python
fig3, ax = plt.subplots(figsize=(8, 6))
d["age_bin"] = pd.cut(d["age"], bins=[0, 5, 10, 15, 20, 30, 40, 60, 200])
med = d.groupby("age_bin", observed=True)["latestPrice"].median()
ax.bar(range(len(med)), med.values, color="seagreen")
ax.set_xticks(range(len(med)))
ax.set_xticklabels([str(i) for i in med.index], rotation=45)
ax.set_xlabel("House age bin (years)")
ax.set_ylabel("Median listing price (USD)")
ax.set_title("Median Listing Price by House Age Group")
plt.tight_layout()
plt.show()
```
![House_Age_vs_Price](images/median_List_price_stat_test2)

#### Conclusion

In conclusion this hypothesis testing shows that there is a statisticaslly significant correlation between listing price and the age of a home in Austin, TX. The correlation is statistically significant but the relationship is not as there is only a very weak negative correlation shown by the spearman rank coefficient value of -0.044. The confidence interval shows that the rho value is always close to zero but just slightly below. As a result of having a p value of 0.0000000794 which is far below the alpha of 0.05 we reject the null hypothesis and conclude that there is a statistically significant correlation between house age and listing price in Austin, TX

## Third Statistical Method

We will be conducting the Wald test with out null hypothesis being that living area in square feet has no linear relationship with latestPrice (conducted both with and without holding the ZIP code constant). The alternative hypothesis is living area in square feet has a positive linear relationship with latestPrice (conducted both with and without holding the ZIP code constant). We will conduct this test with a significance level of 0.05

Four regression models were evaluated: a simple linear regression, a regression controlling for ZIP code, and both models repeated after removing 15 observations above the 99.9th-percentile living-area cutoff of 9,634.62 square feet. ZIP codes with fewer than 100 listings were excluded from the analysis leaving us with 37 of 48 ZIP codes.

```Python
# Filter ZIP codes with at least 100 houses
zip_counts = housing_df['zipcode'].value_counts()
eligible_zipcodes = zip_counts[zip_counts >= 100]
print('Total zipcodes:', housing_df['zipcode'].nunique())
print('ZIP codes with at least 100 houses:', len(eligible_zipcodes))
print('ZIP codes with less than 100 houses:', (zip_counts < 100).sum())

valid_zipcodes = zip_counts[zip_counts >= 100].index
filtered_df = housing_df[housing_df['zipcode'].isin(valid_zipcodes)].copy()

#filter out outliers in livingAreaSqFt using the 99.9th percentile cutoff
sqft_cutoff = filtered_df['livingAreaSqFt'].quantile(0.999)
sqft_filtered_df = filtered_df[filtered_df['livingAreaSqFt'] <= sqft_cutoff].copy()
sqft_filtered_df.shape
print(len(filtered_df[filtered_df['livingAreaSqFt'] > sqft_cutoff]), "rows removed due to livingAreaSqFt outliers using 99.9th percentile cutoff of", sqft_cutoff.round(2))
```
```text
Total zipcodes: 48
ZIP codes with at least 100 houses: 37
ZIP codes with less than 100 houses: 11
15 rows removed due to livingAreaSqFt outliers using 99.9th percentile cutoff of 9634.62
```

This first test was done between just the living area square footage and the listing price including the extreme values for square footage

```Python
import statsmodels.formula.api as smf

# Fit a linear regression model using OLS with robust standard errors (HC3) with ZIP codes removed
# from dataset that had less than 100 houses. Model linear relationship between latestPrice and
# livingAreaSqFt.
model = smf.ols(formula='latestPrice ~ livingAreaSqFt', data=filtered_df).fit(cov_type='HC3')
```
The second test was just done between the living area square footage and latestPrice, but this one removed the extreme values from square footage.

```Python
# Same model as above but with outliers in livingAreaSqFt removed using the 99.9th percentile cutoff.
model_1 = smf.ols(formula='latestPrice ~ livingAreaSqFt', data=sqft_filtered_df).fit(cov_type='HC3')

```
The third test includes ZIP code as a categorical variable to hold zip code constant and determine if there is a statistical relationship between the coefficient and latestPrice (this test included the extreme values in square footage).

```Python
# Linear regression model without removing outliers in livingAreaSqFt but including ZIP code
# as a categorical variable in the model to get relationship holding ZIP code constant.
model_2 = smf.ols(formula='latestPrice ~ livingAreaSqFt + C(zipcode)', data=filtered_df).fit(cov_type='HC3')

```
Lastly, this final test does the same test as above with the extreme values in square footage removed.

```Python
# Same model as above but with outliers in livingAreaSqFt removed using the 99.9th percentile cutoff.
model_3 = smf.ols(formula='latestPrice ~ livingAreaSqFt + C(zipcode)', data=sqft_filtered_df).fit(cov_type='HC3')

```


We then create a visualization
```Python
# 15 extreme values from square footage
extreme_sqft_values = filtered_df.loc[
    ~filtered_df.index.isin(sqft_filtered_df.index)
]

x = np.linspace(
    filtered_df['livingAreaSqFt'].min(),
    filtered_df['livingAreaSqFt'].max(),
    200
)

#create x-values for all and filtered sets and add to dataframe
x_filtered = np.linspace(
    sqft_filtered_df['livingAreaSqFt'].min(),
    sqft_filtered_df['livingAreaSqFt'].max(),
    200
)

sqft_all = pd.DataFrame({'livingAreaSqFt': x})
sqft_filtered = pd.DataFrame({'livingAreaSqFt': x_filtered})

# plot
fig, ax = plt.subplots(figsize=(10, 6))

# Homes not including the extreme sqft observations
ax.scatter(
    sqft_filtered_df['livingAreaSqFt'],
    sqft_filtered_df['latestPrice'],
    alpha=0.1,
    s=12,
    label='Homes within extreme value cutoff'
)

# Homes marked as extreme sqft observations
ax.scatter(
    extreme_sqft_values['livingAreaSqFt'],
    extreme_sqft_values['latestPrice'],
    marker='x',
    color='red',
    alpha=0.7,
    s=40,
    label='Homes with extreme sqft values (>9634.62 sqft)'
)

# Regression lines from simple linear models without holding ZIP code constant
ax.plot(
    x,
    model.predict(sqft_all),
    linewidth=2,
    label='Regression with Extreme Values'
)

ax.plot(
    x_filtered,
    model_1.predict(sqft_filtered),
    linewidth=2,
    label='Regression without Extreme Values'
)

ax.set_xlabel('Living Area (Square Feet)')
ax.set_ylabel('Latest Price ($)')
ax.set_title('Relationship Between Living Area and Latest Price')
ax.ticklabel_format(style='plain', axis='y')
ax.grid(alpha=0.2)
ax.legend()
plt.tight_layout()
plt.show()

```

![living_area_vs_Price](images/living_area_vs_price.png)

Next we run through fitted model data for each model to get statistics from the each model. We return in table format and include a column for decision to reject or fail to reject.

```Python
# Combine the models above into a dictionary.
models = {
    'Price vs. Square Footage (includes extreme square footage values):': model,
    'Price vs. Square Footage (extreme square footage values removed):' : model_1,
    'Price vs. Square Footage + Zip codes (includes extreme square footage values):': model_2,
    'Price vs. Square Footage + Zip codes (extreme square footage values removed):': model_3
}

# Run through fitted model data for each model to get statistics from the each model.
# Return in table format and include a column for decision to reject or fail to reject.
table = []

for name, fitted_model in models.items():
    beta = fitted_model.params['livingAreaSqFt']
    se = fitted_model.bse['livingAreaSqFt']
    z_stat = fitted_model.tvalues['livingAreaSqFt']
    p_one_side = norm.sf(z_stat)

    table.append({
        'Model': name,
        'N': int(fitted_model.nobs),
        'Coefficient ($/sq ft)': beta,
        'Robust SE': se,
        'Wald Statistic (z)': z_stat,
        'One-sided P-Value': p_one_side,
        'R Squared': fitted_model.rsquared,
        'Decision': ('Reject Null' if p_one_side < 0.05
        else 'Fail to Reject Null')
    })

wald_results = pd.DataFrame(table)
display(
    wald_results.style.format({
        'Coefficient ($/sq ft)': '${:.2f}',
        'Robust SE': '{:.2f}',
        'Wald Statistic (z)': '{:.2f}',
        'One-sided P-Value': '{:.2f}',
        'R Squared': '{:.2f}'
    }))

```

 | Model                                                                          |     N |   Coefficient ($/sq ft) |   Robust SE |   Wald Statistic (z) |   One-sided P-Value |   R Squared | Decision            |
|:-------------------------------------------------------------------------------|------:|------------------------:|------------:|---------------------:|--------------------:|------------:|:--------------------|
| Price vs. Square Footage (includes extreme square footage values):             | 14934 |                  152.35 |      103.11 |                 1.48 |              0.0698 |      0.2169 | Fail to Reject Null |
| Price vs. Square Footage (extreme square footage values removed):              | 14919 |                  254.38 |        7.88 |                32.27 |              0      |      0.367  | Reject Null         |
| Price vs. Square Footage + Zip codes (includes extreme square footage values): | 14934 |                  122.12 |      139.36 |                 0.88 |              0.1905 |      0.4083 | Fail to Reject Null |
| Price vs. Square Footage + Zip codes (extreme square footage values removed):  | 14919 |                  266.55 |       10.48 |                25.43 |              0      |      0.5664 | Reject Null         |

#### Conclusion

When all observations were included, the estimated coefficients were 152.35 per square foot without controlling the ZIP code and 122.12 per square foot with controlling the ZIP code. Neither model provided sufficient evidence to reject the null hypothesis at the 5% significance level with p-values of .07 and .19 respectively.

After removing the extreme square footage values, the estimated codfficients increased to 254.38 and 266.55 per square foot, respectively. Both models provided strong statistical evidence to reject the null hypothesis at a 5% significance level with p-values of 0 for both.

These results indicate that the statistical conclusion is sensitive to the inclusion of the extreme square footage observations. The similar pattern across the two types of models suggest that this sensitivity is evident both with and without controlling the ZIP codes.

# Primary/Machine Learning Analysis

To predict housing prices we formulated this as a supervised regression problem. We did this because the dataset contains labeled observations which means we can train models using the known sale prices as the target variables. We evaluated four different models: linear regression, decision tree regression, support vector regression (SVR) and random forest regression. Our objective was to identify the model that best explained the variation in housing prices while minimizing the prediction error between the model's estimated prices and the actual values of the target variable latestPrice.

Our first step is ti set the features and target variable. We also remove a few features that aren't necessary. We also turn boolean features into one column which indicates if it has the feature or not
```Python
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (cross_val_score, KFold, train_test_split,
                                     RandomizedSearchCV, learning_curve,
                                     validation_curve)
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, root_mean_squared_error

# Copy dataframe to avoid modifying the original data.
model_df = housing_df.copy()

# Identify numeric and categorical features removing identifiers or features that are not relevevant for modeling.
numeric_features = ['latitude', 'longitude', 'propertyTaxRate', 'garageSpaces', 'parkingSpaces', 'yearBuilt', 'numPriceChanges',
                    'latest_saleyear', 'numOfAccessibilityFeatures', 'numOfAppliances', 'numOfParkingFeatures',
                    'numOfPatioAndPorchFeatures', 'numOfSecurityFeatures', 'numOfWaterfrontFeatures', 'numOfWindowFeatures', 'numOfCommunityFeatures',
                    'lotSizeSqFt', 'livingAreaSqFt', 'numOfPrimarySchools', 'numOfElementarySchools', 'numOfMiddleSchools', 'numOfHighSchools',
                    'avgSchoolDistance', 'avgSchoolRating', 'avgSchoolSize', 'MedianStudentsPerTeacher', 'numOfBathrooms', 'numOfBedrooms',
                    'numOfStories']
categorical_features = ['city', 'zipcode', 'homeType']

bool_features =  ['hasAssociation', 'hasCooling', 'hasGarage', 'hasHeating', 'hasSpa', 'hasView']
for col in bool_features:
    model_df[col] = model_df[col].astype(int)

model_df['zipcode'] = model_df['zipcode'].astype(str)

# Define the features and target variable for modeling. The target variable is 'latestPrice' and the features are the numeric and
# categorical features identified above. Change the 'zipcode' feature to a string type to treat it as a categorical variable for modeling.
X = model_df[numeric_features + categorical_features + bool_features].copy()
y = model_df['latestPrice'].copy()
display(X.shape)
display(y.shape)
```
```text
(15171, 38)
(15171,)
```
We then check the outliers for living area and lot size
```Python
# Set up the matplotlib figure with two subplots side-by-side
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Create a box plot for livingAreaSqFt
sns.boxplot(data=housing_df, y='livingAreaSqFt', ax=axes[0], color='skyblue')
axes[0].set_title('Distribution of Living Area (SqFt)')
axes[0].set_ylabel('Living Area (SqFt)')
axes[0].grid(True, linestyle='--', alpha=0.6)

# Create a box plot for lotSizeSqFt
sns.boxplot(data=housing_df, y='lotSizeSqFt', ax=axes[1], color='salmon')
axes[1].set_title('Distribution of Lot Size (SqFt)')
axes[1].set_ylabel('Lot Size (SqFt)')
axes[1].grid(True, linestyle='--', alpha=0.6)

# Adjust the layout and display the plots
plt.tight_layout()
plt.show()
```
![Lot size and living area dist](images/area_lot_size_dist)

From the graphs we see there are some outliers in the distribution that are far beyond what's normal. We then setup a filtered dataset that removes homes that are above the 99.9% quartile for livingAreaSqFt to analyze if this affects how the model can explain the variance of the target variable. The target variable is highly skewed right so we transform the target variable with a logarithmic transformation to use as another form of analysis between the models. We also do this transofrmation for lotSizeSqFt and livingAreaSqFt

We also noticed there are some suspiciousy low prices which are presumably rent prices that were erroniously catalogued in the housing database as the house price. As a result we removed all homes with prices under $50,000. We also removed all empty lots (zero beds, baths, or living area under 200 sqft) since empty lots follow different pricing patterns from homes.

```Python
print("Prices under $50k:", (housing_df['latestPrice'] < 50_000).sum())
print("Living area < 200 sqft:", (housing_df['livingAreaSqFt'] < 200).sum())
print("Zero bathrooms or bedrooms:", ((housing_df['numOfBathrooms'] == 0) | (housing_df['numOfBedrooms'] == 0)).sum())
```
```text
Prices under $50k: 14
Living area < 200 sqft: 0
Zero bathrooms or bedrooms: 137
```
```Python
# Define features and target for modeling removing outliers in livingAreaSqFt using the 99.9th percentile cutoff. The target variable is
# 'latestPrice' and the features are the numeric and categorical features identified above.
adj_model = model_df[
    (model_df['latestPrice'] >= 50_000) &
    (model_df['numOfBathrooms'] > 0) &
    (model_df['numOfBedrooms'] > 0) &
    (model_df['lotSizeSqFt'] > 0)
].copy()


sqft_cutoff_model = adj_model['livingAreaSqFt'].quantile(0.999)
sqft_filt_model_df = adj_model[adj_model['livingAreaSqFt'] <= sqft_cutoff_model].copy()

X_filt = sqft_filt_model_df[numeric_features + categorical_features + bool_features].copy()
y_filt = sqft_filt_model_df['latestPrice'].copy()
```
```Python
# Do log transformation on skewed features 'lotSizeSqFt' and 'livingAreaSqFt',
# and target variable 'latestPrice'.
log_model_df = sqft_filt_model_df.copy()

for col in ["lotSizeSqFt", "livingAreaSqFt", "latestPrice"]:
    log_model_df[col] = np.log1p(log_model_df[col].clip(lower=0))


X_filt_log = log_model_df[numeric_features + categorical_features + bool_features].copy()
y_filt_log = log_model_df['latestPrice'].copy()
```
Finally, we do some feature extraction, creating features that may be helpful: house_age, dist_downtown (distance from the house to downtown austin), live_to_lot_ratio (ratio of living area to lot area), and bath_to_bed_ratio (ratio of bathrooms to bedrooms).
```Python
final_model_df = log_model_df.copy()
final_model_df['house_age'] = final_model_df['latest_saleyear'] - final_model_df['yearBuilt']
final_model_df['dist_downtown'] = np.sqrt(
    (final_model_df['latitude'] - 30.2672)**2 + (final_model_df['longitude'] - (-97.7431))**2
)
final_model_df['live_to_lot_ratio'] = final_model_df['livingAreaSqFt'] / final_model_df['lotSizeSqFt']
final_model_df['bath_to_bed_ratio'] = final_model_df['numOfBathrooms'] / np.maximum(1,final_model_df['numOfBedrooms'])

numeric_features.extend(['house_age', 'dist_downtown', 'live_to_lot_ratio', 'bath_to_bed_ratio'])

X_final = final_model_df[numeric_features + categorical_features + bool_features].copy()
y_final = final_model_df['latestPrice'].copy()

```

Next we split the data. We conduct four splits of the data to analyze between different correlations of the data. The first split uses the full dataset. The second split filters out all of the previously mentioned outliers (top 0.1% of living area, prices under $50k, and empty lots). The third split uses this filtered dataset and also uses the log transormed versions of the target variable, lotSizeSqFt, and livingAreaSqFt. The final split includes all of these changes as well as the additional features obtained through feature extraction.
```Python
# All model data: Training|Validation vs. Testing Data (split 80% vs. 20% for training and testing data, then
# split the 80% to 60% training and 20% validation data). Display the shape of the training,
# validation, and testing data to verify the splits.

X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=0)

print('Training data shape:', X_train.shape)
print('Validation data shape:', X_val.shape)
print('Testing data shape:', X_test.shape)
```
```text
Training data shape: (9102, 38)
Validation data shape: (3034, 38)
Testing data shape: (3035, 38)
```
```Python
# Data filtered to exclude outliers

X_filt_train_val, X_filt_test, y_filt_train_val, y_filt_test = train_test_split(X_filt, y_filt, test_size=0.2, random_state=0)
X_filt_train, X_filt_val, y_filt_train, y_filt_val = train_test_split(X_filt_train_val, y_filt_train_val, test_size=0.25, random_state=0)

print('Training data shape:', X_filt_train.shape)
print('Validation data shape:', X_filt_val.shape)
print('Testing data shape:', X_filt_test.shape)
```
```text
Training data shape: (9003, 38)
Validation data shape: (3001, 38)
Testing data shape: (3001, 38)

```
```Python
# Data filtered for outliers with log transformations for two features and the target variable

X_filt_log_train_val, X_filt_log_test, y_log_train_val, y_log_test = train_test_split(X_filt_log, y_filt_log, test_size=0.2, random_state=0)
X_filt_log_train, X_filt_log_val, y_log_train, y_log_val = train_test_split(X_filt_log_train_val, y_log_train_val, test_size=0.25, random_state=0)

print('Training data shape:', X_filt_log_train.shape)
print('Validation data shape:', X_filt_log_val.shape)
print('Testing data shape:', X_filt_log_test.shape)
```
```text
Training data shape: (9003, 38)
Validation data shape: (3001, 38)
Testing data shape: (3001, 38)

```
```Python
#Data with all of the previous preprocessing steps (log-transformed variables, filtered for outliers)
#Also has additional features obtained through extraction.

X_final_train_val, X_final_test, y_final_train_val, y_final_test = train_test_split(X_final, y_final, test_size=0.2, random_state=0)
X_final_train, X_final_val, y_final_train, y_final_val = train_test_split(X_final_train_val, y_final_train_val, test_size=0.25, random_state=0)

print('Training data shape:', X_final_train.shape)
print('Validation data shape:', X_final_val.shape)
print('Testing data shape:', X_final_test.shape)
```
```text
Training data shape: (9003, 42)
Validation data shape: (3001, 42)
Testing data shape: (3001, 42)
```
Next we define preprocessing pipelines for numeric and categorical features. The numeric features are scalled using StandardScaler while the categorical features will be one-hot encoded using OneHotEncoder. The ColumnTransformer will combine these two pipelines into a single preprocessing step that can be applied to the data before modeling
```Python
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, lambda df: [col for col in numeric_features if col in df.columns]),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='passthrough'
)
```
Next we create a dictionary of our models to test and we set up a standard KFold cross-validation with 5 folds. The model dictionary will serve to conduct initial evaluation. Linear Regression was chosen as a baseline comparison to determine if the model can find linear patterns to explain the data. Decision Tree and Random Forest were utilized to investigate the non-linear patterns in the data. Support Vector Regression was utilized to see if looking at features in a higher dimensional feature space might help to recognize patterns in the data
```Python
# Set the cross-validation strategy.
cv = KFold(n_splits=5, shuffle=True, random_state=0)

# Define a dictionary of models to be evaluated. Each model is wrapped in a Pipeline that includes the preprocessing step defined above.
# The models included are Linear Regression, Decision Tree, Support Vector Machine, and Random Forest.

models = {
    'Linear Regression': Pipeline([
        ('preprocess', preprocessor),
        ('model', LinearRegression())
    ]),
    'Decision Tree': Pipeline([
        ('preprocess', preprocessor),
        ('model', DecisionTreeRegressor(random_state=0))
        ]),
    'Support Vector Machine': Pipeline([
        ('preprocess', preprocessor),
        ('model', SVR(kernel='rbf'))
    ]),
    'Random Forest': Pipeline([
        ('preprocess', preprocessor),
        ('model', RandomForestRegressor(random_state=0))
    ]),
}
```

We now generate R^2 scores and standard deviations in order to compare performance of our models
```Python
# For each model in the dictionary, perform cross-validation using the training data and calculate the R^2 score.
# Print the mean R^2 score and standard deviation across folds for each model. This will help evaluate the baseline
# performance of each model on the training data.

for model_name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='r2', n_jobs=-1)
    print(f'{model_name} Mean R^2 Score/Standard Deviation: {scores.mean():.3f} / {scores.std():.3f}')
```
```text
Linear Regression Mean R^2 Score/Standard Deviation: 0.401 / 0.368
Decision Tree Mean R^2 Score/Standard Deviation: 0.449 / 0.089
Support Vector Machine Mean R^2 Score/Standard Deviation: -0.063 / 0.013
Random Forest Mean R^2 Score/Standard Deviation: 0.711 / 0.056
```
From the initial baseline, we removed the outlier values. After evaluation, we can see that it improves the performance of the Linear Regression model. However, the other models perform about the same.
```Python
# Cross validation for filtered dataset
for model_name, model in models.items():
    scores = cross_val_score(model, X_filt_train, y_filt_train, cv=cv, scoring='r2', n_jobs=-1)
    print(f'{model_name} Mean R^2 Score/Standard Deviation: {scores.mean():.3f} / {scores.std():.3f}')
```
```text
Linear Regression Mean R^2 Score/Standard Deviation: 0.672 / 0.039
Decision Tree Mean R^2 Score/Standard Deviation: 0.432 / 0.112
Support Vector Machine Mean R^2 Score/Standard Deviation: -0.071 / 0.013
Random Forest Mean R^2 Score/Standard Deviation: 0.712 / 0.023
```
Now we test the filtered dataset with the log transformed features and target variable. This improves the performance of all of the models rather significantly. The Support Vector Machine especially sees an improvement, jumping from -0.071 to 0.795, becoming the second best performing model, closely behind random fores
```Python
# Cross validation for filtered data set with log transformations.

for model_name, model in models.items():
    scores = cross_val_score(model, X_filt_log_train, y_log_train, cv=cv, scoring='r2', n_jobs=-1)
    print(f'{model_name} Mean R^2 Score/Standard Deviation: {scores.mean():.3f} / {scores.std():.3f}')
```
```text
Linear Regression Mean R^2 Score/Standard Deviation: 0.784 / 0.007
Decision Tree Mean R^2 Score/Standard Deviation: 0.612 / 0.007
Support Vector Machine Mean R^2 Score/Standard Deviation: 0.795 / 0.005
Random Forest Mean R^2 Score/Standard Deviation: 0.803 / 0.002

```
Lastly, we run evaluation on the final dataset, including all of the previous changes and transformations, as well as the inclusion of additional features created through feature extraction. This results in improvements to all four models, although the improvements are very small (increase to R^2 of about 0.01).
```Python
# Cross validation for final data set, filtered, log transformed, and with additional features

for model_name, model in models.items():
    scores = cross_val_score(model, X_final_train, y_final_train, cv=cv, scoring='r2', n_jobs=-1)
    print(f'{model_name} Mean R^2 Score/Standard Deviation: {scores.mean():.3f} / {scores.std():.3f}')
```
```text
Linear Regression Mean R^2 Score/Standard Deviation: 0.793 / 0.005
Decision Tree Mean R^2 Score/Standard Deviation: 0.619 / 0.019
Support Vector Machine Mean R^2 Score/Standard Deviation: 0.803 / 0.006
Random Forest Mean R^2 Score/Standard Deviation: 0.808 / 0.006

```
After doing our comparisons we look to tune our hyperparameters. For tuning we use randomized search vice a grid search to use less computational resources due to resource constraints and how computationally expensive it would be to do a full grid search on all the random forest and SVR parameters for a large dataset.

First, we will evaluate using regularization to see if we might be able to improve how the model is able to recognize patterns linearly. We evaluate adjustments in the alpha parameter to take different step sizes for gradient descent and we adjust the L1_ratio to try different ratios of weights for Ridge and Lasso regularization within the Elastic Net.
```Python
# Randomized Search for Hyperparameter Tuning of Elastic Net Regularization using filtered low and livingAreasqft data and log-transformed feature and target variables.
# Chose the combination of filtered livingAreasqft data and log-transformed target variable since it had the best baseline performance for R^2
# out of the three data combinations evaluated above.
from scipy.stats import loguniform

en = Pipeline([
    ('preprocess', preprocessor),
    ('model', ElasticNet(alpha=0.1, max_iter=20000, random_state=0))
    ])

en_param_grid = {
    'model__alpha': loguniform(1e-5, 10),
    'model__l1_ratio': [0.2, 0.5, 0.7, 1.0]
}

en_random_search = RandomizedSearchCV(
    estimator=en,
    param_distributions=en_param_grid,
    n_iter=20,
    cv=cv,
    scoring='r2',
    random_state=0,
    n_jobs=1,
    verbose=1
)

en_random_search.fit(X_filt_log_train, y_log_train)
print(f'Best parameters found: {en_random_search.best_params_}')
print(f'Best R^2 score from cross-validation using log transformed target: {en_random_search.best_score_:.3f}')
```
```text
Fitting 5 folds for each of 20 candidates, totalling 100 fits
Best parameters found: {'model__alpha': np.float64(2.1891618132748272e-05), 'model__l1_ratio': 0.2}
Best R^2 score from cross-validation using log transformed target: 0.784

```
The best R-squared value from the random search came up with 0.784 showing that regularization did not improve performance over our baseline Linear Regression model.

We then perform hyperparameter tuning for our Support Vector Regression model. The hyperparameters evaluated are C, gamma, and epsilon. Where C is the penalty given to predicting a value outside of the epsilon region, gamma controls the influence of a training observation when using a kernel, and epsilon is the tolerance region around a predicted regression function within which errors are not penalized.
```Python
# Plot validation curves through various C-values on training data and cross-validation.
c_range = [0.1, 0.5, 1, 5, 10, 20, 30, 40, 50, 100, 200, 300, 400, 500]

train_scores, val_scores = validation_curve(
    models['Support Vector Machine'], X_final_train, y_final_train, param_name='model__C',
    param_range=c_range, cv=cv, scoring='r2', n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
cross_val_mean = val_scores.mean(axis=1)

plt.figure(figsize=(8,5))

plt.plot(c_range, train_mean, marker='o', label='Training R^2')
plt.plot(c_range, cross_val_mean, marker='o', label='Cross-validation R^2')

plt.xlabel('C Penalty Value')
plt.ylabel('R^2 Score')
plt.title('Validation Curve - SVR')
plt.legend()
plt.grid(alpha=0.2)
plt.show()
```
![svr c penalty](images/svr_c_val_curve)

```Python
# Plot validation curves through various gamma values on training data and cross-validation.
gamma_range = [.00001, .0001, .001, .01, .1, 1]

train_scores, val_scores = validation_curve(
    models['Support Vector Machine'], X_final_train, y_final_train, param_name='model__gamma',
    param_range=gamma_range, cv=cv, scoring='r2', n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
cross_val_mean = val_scores.mean(axis=1)

plt.figure(figsize=(8,5))

plt.plot(gamma_range, train_mean, marker='o', label='Training R^2')
plt.plot(gamma_range, cross_val_mean, marker='o', label='Cross-validation R^2')

plt.xlabel('Gamma Value')
plt.ylabel('R^2 Score')
plt.title('Validation Curve - SVR')
plt.legend()
plt.grid(alpha=0.2)
plt.show()
```
![svr gamma val curve](images/svr_gamma_val_curve)

```Python
# Plot validation curves through various epsilon values on training data and cross-validation.
epsilon_range = [.00001, .0001, .001, .01, .1, 0.5, 1]

train_scores, val_scores = validation_curve(
    models['Support Vector Machine'], X_final_train, y_final_train, param_name='model__epsilon',
    param_range=epsilon_range, cv=cv, scoring='r2', n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
cross_val_mean = val_scores.mean(axis=1)

plt.figure(figsize=(8,5))

plt.plot(epsilon_range, train_mean, marker='o', label='Training R^2')
plt.plot(epsilon_range, cross_val_mean, marker='o', label='Cross-validation R^2')

plt.xlabel('Epsilon Value')
plt.ylabel('R^2 Score')
plt.title('Validation Curve - SVR')
plt.legend()
plt.grid(alpha=0.2)
plt.show()
```
![svr epsilon val curve](images/svr_epsilon_val_curve.png)

```Python
SVR_param_grid = {
    'model__C': [0.5, 1, 5, 10],
    'model__gamma': [.00001, .0001, .001],
    'model__epsilon': [.00001, .0001, .001, .01, .1]
}

svr_random_search = RandomizedSearchCV(
    estimator=models['Support Vector Machine'],
    param_distributions=SVR_param_grid,
    n_iter=20,
    cv=cv,
    scoring='r2',
    random_state=0,
    n_jobs=1,
    verbose=1
)

svr_random_search.fit(X_final_train, y_final_train)
print(f'Best parameters found: {svr_random_search.best_params_}')
print(f'Best R^2 score from cross-validation using log transformed target: {svr_random_search.best_score_:.3f}')
```
```text
Fitting 5 folds for each of 20 candidates, totalling 100 fits
Best parameters found: {'model__gamma': 0.001, 'model__epsilon': 0.1, 'model__C': 10}
Best R^2 score from cross-validation using log transformed target: 0.808
```
Lastly, we tune the hyperparameters for the Random Forest Model. The hyperparameters evaluated were n_estimators, max_depth, min_samples_split, min_samples_leaf, and max_features. Where n_estimators is how many trees we want to build, max_depth is how complex we want the tree to be, min_samples_split is how many samples we want before the tree can split, min_samples_leaf is the minimum number of observations required in a terminal leaf, and max_features is the proportion of features randomly considered when evaluating potential splits at each node
```Python
# Plot validation curves through various tree depths on training data and cross-validation.
depth_range = [5, 10, 15, 20, 30]

train_scores, val_scores = validation_curve(
    models['Random Forest'], X_final_train, y_final_train, param_name='model__max_depth',
    param_range=depth_range, cv=cv, scoring='r2', n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
cross_val_mean = val_scores.mean(axis=1)

plt.figure(figsize=(8,5))

plt.plot(depth_range, train_mean, marker='o', label='Training R^2')
plt.plot(depth_range, cross_val_mean, marker='o', label='Cross-validation R^2')

plt.xlabel('Maximum Tree Depth')
plt.ylabel('R^2 Score')
plt.title('Validation Curve - Random Forest')
plt.legend()
plt.grid(alpha=0.2)
plt.show()
```
![random forest val curve max depth](images/rand_forest_val_curve_max_depth)

```Python
# Plot validation curves through various min_sample_leaf values on training data and cross-validation.
sample_leaf_range = [1, 2, 4, 6, 8, 10, 15, 20]

train_scores, val_scores = validation_curve(
    models['Random Forest'], X_final_train, y_final_train, param_name='model__min_samples_leaf',
    param_range=sample_leaf_range, cv=cv, scoring='r2', n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
cross_val_mean = val_scores.mean(axis=1)

plt.figure(figsize=(8,5))

plt.plot(sample_leaf_range, train_mean, marker='o', label='Training R^2')
plt.plot(sample_leaf_range, cross_val_mean, marker='o', label='Cross-validation R^2')

plt.xlabel('Minimum Samples per Leaf')
plt.ylabel('R^2 Score')
plt.title('Validation Curve - Random Forest')
plt.legend()
plt.grid(alpha=0.2)
plt.show()
```
![rand forest min samples](images/rand_forest_val_curve_min_samples)

```Python
# Plot validation curves through various min_sample_split values on training data and cross-validation.
sample_split_range = [1, 2, 4, 6, 8, 10, 15, 20]

train_scores, val_scores = validation_curve(
    models['Random Forest'], X_final_train, y_final_train, param_name='model__min_samples_split',
    param_range=sample_split_range, cv=cv, scoring='r2', n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
cross_val_mean = val_scores.mean(axis=1)

plt.figure(figsize=(8,5))

plt.plot(sample_split_range, train_mean, marker='o', label='Training R^2')
plt.plot(sample_split_range, cross_val_mean, marker='o', label='Cross-validation R^2')

plt.xlabel('Minimum Samples per Split')
plt.ylabel('R^2 Score')
plt.title('Validation Curve - Random Forest')
plt.legend()
plt.grid(alpha=0.2)
plt.show()
```
![rand forest min samples split](images/rand_forest_val_curve_min_samples_split)

```Python
# Plot validation curves through various numbers of estimators on training data and cross-validation.
estimator_range = [100, 150, 200, 250, 300, 350, 400]

train_scores, val_scores = validation_curve(
    models['Random Forest'], X_final_train, y_final_train, param_name='model__n_estimators',
    param_range=estimator_range, cv=cv, scoring='r2', n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
cross_val_mean = val_scores.mean(axis=1)

plt.figure(figsize=(8,5))

plt.plot(estimator_range, train_mean, marker='o', label='Training R^2')
plt.plot(estimator_range, cross_val_mean, marker='o', label='Cross-validation R^2')

plt.xlabel('Number of Estimators')
plt.ylabel('R^2 Score')
plt.title('Validation Curve - Random Forest')
plt.legend()
plt.grid(alpha=0.2)
plt.show()
```
![rand forest estimators](images/rand_forest_val_curve_estimators)

We then do randomized search for hyperparameter tuning of random forest regressor using filtered livingAreasqft data and log-transformed target variable. We chose the combination of filtered livingAreasqft data and log transformed target variale since it had the best baseline performance for R^2
```Python
rf_param_grid = {
    'model__n_estimators': [150, 200, 250],
    'model__max_depth': [10, 15, 20],
    'model__min_samples_split': [2, 4, 6, 8],
    'model__min_samples_leaf': [2, 4, 6],
    'model__max_features': [0.5, 0.75, 1.0]
}

rf_random_search = RandomizedSearchCV(
    estimator=models['Random Forest'],
    param_distributions=rf_param_grid,
    n_iter=20,
    cv=cv,
    scoring='r2',
    random_state=0,
    n_jobs=1,
    verbose=1
)

rf_random_search.fit(X_final_train, y_final_train)
print(f'Best parameters found: {rf_random_search.best_params_}')
print(f'Best R^2 score from cross-validation using log transformed target: {rf_random_search.best_score_:.3f}')
```
```text
Fitting 5 folds for each of 20 candidates, totalling 100 fits
Best parameters found: {'model__n_estimators': 150, 'model__min_samples_split': 4, 'model__min_samples_leaf': 2, 'model__max_features': 0.5, 'model__max_depth': 20}
Best R^2 score from cross-validation using log transformed target: 0.814

```
```Python
# Define the two models using the best estimator parameters from the random searches
# conducted above.
tuned_svr_model = svr_random_search.best_estimator_
tuned_rf_model = rf_random_search.best_estimator_
```
We create a function to plot learning curves of models for comparison through cross validation
```Python
def plot_learning_curve(model, X, y, title):

    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, scoring='r2', train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1)

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)

    cross_val_mean = val_scores.mean(axis=1)
    cross_val_std = val_scores.std(axis=1)

    plt.figure(figsize=(8,5))

    plt.plot(train_sizes, train_mean, marker='o', label='Training R^2')
    plt.plot(train_sizes, cross_val_mean, marker='o', label='Cross-validation R^2')

    plt.fill_between(
        train_sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15
    )

    plt.fill_between(
        train_sizes,
        cross_val_mean - cross_val_std,
        cross_val_mean + cross_val_std,
        alpha=0.15
    )

    plt.xlabel('Number of Training Samples')
    plt.ylabel('R^2 Score')
    plt.title(title)

    plt.legend()
    plt.grid(alpha=0.2)
    plt.show()

plot_learning_curve(tuned_svr_model, X_final_train, y_final_train, 'Learning Curve - Support Vector Regression')
plot_learning_curve(tuned_rf_model, X_final_train, y_final_train, 'Learning Curve - Random Forest')
```
![learning curve comparison](images/learning_curve_comparison)

Both of the learning curves appear to generalize reasonably well within the sample data for both the tuned SVR and Random Forest models. At the smaller number of training samples, the larger gap between the training R^2 value and Cross-validation R^2 value points to overfitting. However, in both models, as training samples increases, the gap closes and the Cross-validation R^2 value continues to increase closing the difference between the training R^2 value and the Cross-validation R^2 value. Though there is still a slight gap at the right side of both plots, it is relatively small and both plots appear to still be slightly increasing. The Random Forest shows more evidence of potential overfitting with the larger gap, so we could review the hyperparameters. We utilized the validation curves to help search for the best parameters to review in the Random Search, however, the parameters are still showing signs of slightly overfitting

```Python
# Predict values using the validation dataset to evaluate generalization.

y_val_pred_svr = tuned_svr_model.predict(X_final_val)

print(f'R^2 score on validation set using log transformed target: {r2_score(y_final_val, y_val_pred_svr):.3f}')
print(f'Mean Squared Error on validation set using log transformed target: {mean_squared_error(y_final_val, y_val_pred_svr):.3f}')
print(f'Mean Absolute Error on validation set using log transformed target: {mean_absolute_error(y_final_val, y_val_pred_svr):.3f}')

y_val_pred_rf = tuned_rf_model.predict(X_final_val)

print(f'\nR^2 score on validation set using log transformed target: {r2_score(y_final_val, y_val_pred_rf):.3f}')
print(f'Mean Squared Error on validation set using log transformed target: {mean_squared_error(y_final_val, y_val_pred_rf):.3f}')
print(f'Mean Absolute Error on validation set using log transformed target: {mean_absolute_error(y_final_val, y_val_pred_rf):.3f}')
```
```text
R^2 score on validation set using log transformed target: 0.794
Mean Squared Error on validation set using log transformed target: 0.060
Mean Absolute Error on validation set using log transformed target: 0.153

R^2 score on validation set using log transformed target: 0.798
Mean Squared Error on validation set using log transformed target: 0.059
Mean Absolute Error on validation set using log transformed target: 0.150

```
```Python
# Calculate the permutation importance using the validation datasets in the SVR model.
from sklearn.inspection import permutation_importance

perm_importance = permutation_importance(
    tuned_svr_model, X_final_val, y_final_val, scoring='r2', n_repeats=10, random_state=0, n_jobs=-1)

importance_df = pd.DataFrame({
    'Feature': X_final_val.columns,
    'Importance': perm_importance.importances_mean,
    'Std': perm_importance.importances_std
}).sort_values('Importance', ascending=False)

display(importance_df)
```
| Index | Feature | Importance | Std |
|---:|---|---:|---:|
| 17 | livingAreaSqFt | 0.475903 | 0.009611 |
| 30 | dist_downtown | 0.466189 | 0.009244 |
| 0 | latitude | 0.107372 | 0.004305 |
| 1 | longitude | 0.102100 | 0.003295 |
| 34 | zipcode | 0.085617 | 0.002417 |
| 16 | lotSizeSqFt | 0.045079 | 0.002329 |
| 23 | avgSchoolRating | 0.040299 | 0.002422 |
| 26 | numOfBathrooms | 0.029951 | 0.001828 |
| 6 | numPriceChanges | 0.022648 | 0.001522 |
| 28 | numOfStories | 0.010234 | 0.001182 |
| 7 | latest_saleyear | 0.009821 | 0.001312 |
| 5 | yearBuilt | 0.009240 | 0.001540 |
| 29 | house_age | 0.008805 | 0.001476 |
| 13 | numOfWaterfrontFeatures | 0.006158 | 0.001154 |
| 35 | homeType | 0.005464 | 0.000887 |
| 21 | numOfHighSchools | 0.004559 | 0.000717 |
| 2 | propertyTaxRate | 0.003507 | 0.001033 |
| 31 | live_to_lot_ratio | 0.002905 | 0.000546 |
| 11 | numOfPatioAndPorchFeatures | 0.002758 | 0.000631 |
| 36 | hasAssociation | 0.002625 | 0.000493 |
| 27 | numOfBedrooms | 0.002077 | 0.000628 |
| 22 | avgSchoolDistance | 0.001752 | 0.000381 |
| 24 | avgSchoolSize | 0.001631 | 0.000836 |
| 9 | numOfAppliances | 0.001439 | 0.000316 |
| 3 | garageSpaces | 0.000885 | 0.000269 |
| 38 | hasGarage | 0.000839 | 0.000416 |
| 32 | bath_to_bed_ratio | 0.000838 | 0.000227 |
| 10 | numOfParkingFeatures | 0.000807 | 0.000233 |
| 18 | numOfPrimarySchools | 0.000792 | 0.000275 |
| 25 | MedianStudentsPerTeacher | 0.000766 | 0.000169 |
| 15 | numOfCommunityFeatures | 0.000627 | 0.000629 |
| 19 | numOfElementarySchools | 0.000472 | 0.000199 |
| 40 | hasSpa | 0.000465 | 0.000454 |
| 39 | hasHeating | 0.000368 | 0.000061 |
| 20 | numOfMiddleSchools | 0.000295 | 0.000221 |
| 12 | numOfSecurityFeatures | 0.000210 | 0.000185 |
| 37 | hasCooling | 0.000092 | 0.000036 |
| 14 | numOfWindowFeatures | 0.000085 | 0.000276 |
| 33 | city | -0.000020 | 0.000060 |
| 4 | parkingSpaces | -0.000024 | 0.000128 |
| 41 | hasView | -0.000033 | 0.000078 |
| 8 | numOfAccessibilityFeatures | -0.000084 | 0.000176 |

```Python
# Plot the values from the permutation results on a horizontal bar chart.
plt.figure(figsize=(8,8))

plt.barh(
    importance_df['Feature'],
    importance_df['Importance'],
    xerr=importance_df['Std']
)

plt.xlabel('Decrease in R^2 Score')
plt.ylabel('Feature')
plt.title('Permutation Importance - SVR')

plt.gca().invert_yaxis()
plt.grid(axis='x', alpha=0.2)
plt.show()
```

![permutation importance](images/permutation_importance)
```Python
# Compare the R^2 scores of the Random Forest and SVR models on the training and validation datasets to see how the models generalize.

svr_train_pred = tuned_svr_model.predict(X_final_train)
svr_val_pred = tuned_svr_model.predict(X_final_val)

rf_train_predict = tuned_rf_model.predict(X_final_train)
rf_val_predict = tuned_rf_model.predict(X_final_val)

#Create a DataFrame to display the R2 scores for each model and sort by the validation R2 score in descending order.
svr_r2 = [r2_score(y_final_train, svr_train_pred), r2_score(y_final_val, svr_val_pred)]
rf_r2 = [r2_score(y_final_train, rf_train_predict), r2_score(y_final_val, rf_val_predict)]

comparison_df = pd.DataFrame([svr_r2, rf_r2], columns=['Train', 'Validation'], index=['SVR', 'Random Forest'])
comparison_df.sort_values(by='Validation', ascending=False, inplace=True)
```
```text
C:\Users\ellio\AppData\Local\Temp\ipykernel_6084\2506739861.py:14: Pandas4Warning: The inplace keyword in DataFrame.sort_values is deprecated and will be removed in a future version (PDEP-8).
See https://pandas.pydata.org/docs/dev/whatsnew/v3.1.0.html#deprecation-inplace for more details.
  comparison_df.sort_values(by='Validation', ascending=False, inplace=True)
```
```Python
# Create a bar plot to visualize the R2 scores of the Random Forest and SVR models on the training and validation datasets.
x = np.arange(len(comparison_df))
width = 0.2

fig, ax = plt.subplots(figsize=(6, 4))

train_bars = ax.bar(x - width, comparison_df['Train'], width, label='Train', alpha=0.8)
val_bars = ax.bar(x, comparison_df['Validation'], width, label='Validation', alpha=0.8)

ax.set_xticks(x)
ax.set_xticklabels(comparison_df.index, rotation=0)
ax.set_ylabel('R^2 Score')
ax.set_ylim(0, 1.12)
ax.set_title('R^2 Score Comparison (tuned models): SVR vs Random Forest')
ax.legend()
ax.grid(axis='y')

for bars in [train_bars, val_bars]:
    for bar in bars:
        ax.annotate(f'{bar.get_height():.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords='offset points',
                    ha='center',
                    va='bottom',
                    fontsize=9)

fig.tight_layout()
plt.show()
```
![score comparison](images/score_comparison)

Next we have to do a hypothesis test to determine if there is a statistical difference between the paired errors for SVR and random forest model. We will use the Wilcoxon Signed-Rank test and our null hypothesis will be that the paired error differences are centered around zero and the alternative hypothesis is the differences aren't centered around zero. Our significance will be 0.05

```Python
# Create a bar plot to visualize the R2 scores of the Random Forest and SVR models on the training and validation datasets.
x = np.arange(len(comparison_df))
width = 0.2

fig, ax = plt.subplots(figsize=(6, 4))

train_bars = ax.bar(x - width, comparison_df['Train'], width, label='Train', alpha=0.8)
val_bars = ax.bar(x, comparison_df['Validation'], width, label='Validation', alpha=0.8)

ax.set_xticks(x)
ax.set_xticklabels(comparison_df.index, rotation=0)
ax.set_ylabel('R^2 Score')
ax.set_ylim(0, 1.12)
ax.set_title('R^2 Score Comparison (tuned models): SVR vs Random Forest')
ax.legend()
ax.grid(axis='y')

for bars in [train_bars, val_bars]:
    for bar in bars:
        ax.annotate(f'{bar.get_height():.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords='offset points',
                    ha='center',
                    va='bottom',
                    fontsize=9)

fig.tight_layout()
plt.show()
```

```Python
from scipy.stats import wilcoxon

# Transform target and predicted values back from log-transformed values
y_val_actual = np.expm1(y_final_val)
y_val_pred_svr = np.expm1(svr_val_pred)
y_val_pred_rf = np.expm1(rf_val_predict)

# Calculate errors between the actual y-values and the predicted y-values.
svr_errors = np.abs(y_val_actual - y_val_pred_svr)
rf_errors = np.abs(y_val_actual - y_val_pred_rf)

# calculate test statistic and p-value of Wilcoxon Signed-Rank Test
statistic, p_value = wilcoxon(svr_errors, rf_errors, alternative='two-sided')

print(f'Wilcoxon statistic: {statistic:.3f}')
print(f'P-value: {p_value:.4f}')

# Calculate paired error difference
error_difference = svr_errors - rf_errors

print(f'Mean paired error difference: ${error_difference.mean():.4f}')
print(f'Median paired error difference: ${np.median(error_difference):.4f}')
```
```text
Wilcoxon statistic: 2142262.000
P-value: 0.0205
Mean paired error difference: $-1455.0635
Median paired error difference: $1761.1928
```

With a p-value of 0.0348 compared to an alpha of 0.05, there is statistical evidence to reject the null hypothesis explaining that there is a difference between the paired errors for the SVR and Random Forest model. The negative mean paired error difference indicates that the SVR model generally had smaller absolute errors. Looking at previous analysis of the two models comparing the performance on the training and validation datasets, the SVR model appears to explain about the same variation (slightly less) in the validation dataset compared to the Random Forest model, at 0.7937 compared to 0.7981, but it appears to generalize better to unseen data. Therefore, the SVR model will be utilized as our final model.

```Python
# Display final model and parameters utilized.
print('Selected Final Model: SVR')
print('Best parameters utilized for SVR:', svr_random_search.best_params_)
```
```text
Selected Final Model: SVR
Best parameters utilized for SVR: {'model__gamma': 0.001, 'model__epsilon': 0.1, 'model__C': 10}

```
```Python
# Predict y-values using test dataset and convert back from log-transformed values.
y_test_pred = tuned_svr_model.predict(X_final_test)
y_test_conv = np.expm1(y_test_pred)
y_final_act = np.expm1(y_final_test)

print(f'Test R^2: {r2_score(y_final_act, y_test_conv): .4f}')
print(f'Test MAE: ${mean_absolute_error(y_final_act, y_test_conv):.2f}')
print(f'Test RMSE: ${root_mean_squared_error(y_final_act, y_test_conv):.2f}')
```
```text
Test R^2:  0.7508
Test MAE: $80181.05
Test RMSE: $180316.01

```
```Python
# Calculate residuals to plot a residual plot.
residuals = y_final_act - y_test_conv

# Plot residuals to see where the errors occur in prediction.
plt.figure(figsize=(9,6))

plt.scatter(y_test_conv, residuals, alpha=0.5)
plt.axhline(y=0, color='red', linestyle='--', linewidth=2)

plt.xlabel('Predicted House Price ($)')
plt.ylabel('Residuals ($)')
plt.title('Residual Plot - Final SVR Model')
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()
```
![svr residual](images/svr_residual)

```Python
# Calculate residuals to plot a residual plot.
residuals = y_test_conv - y_final_act

# Plot residuals to see where the errors occur in prediction.
plt.figure(figsize=(9,6))

plt.scatter(y_final_act, residuals, alpha=0.5)
plt.axhline(y=0, color='red', linestyle='--', linewidth=2)

plt.xlabel('Actual House Price ($)')
plt.ylabel('Residuals ($)')
plt.title('Residual Plot - Final SVR Model')
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()
```
![svr residual actual](images/svr_residual_actual)

```Python
mape = np.mean(np.abs((y_final_act - y_test_conv) / y_final_act)) * 100
print(f'Test MAPE: {mape:.2f}%')
wape = mean_absolute_error(y_final_act, y_test_conv) / np.mean(y_final_act) * 100
print(f'Test WAPE: {wape:.2f}%')
```
```text
Test MAPE: 16.73%
Test WAPE: 15.98%
```

```Python
over_1_5m = y_final_act > 1_500_000
under_1_5m = y_final_act <= 1_500_000

mape_over_1_5m = np.mean(
    np.abs((y_final_act[over_1_5m] - y_test_conv[over_1_5m]) /
           y_final_act[over_1_5m])
) * 100

print(f'Houses above $1.5M: {over_1_5m.sum()}')
print(f'Test MAPE for houses above $1.5M: {mape_over_1_5m:.2f}%')

mape_under_1_5m = np.mean(
    np.abs((y_final_act[under_1_5m] - y_test_conv[under_1_5m]) /
           y_final_act[under_1_5m])
) * 100

print(f'Houses below $1.5M: {under_1_5m.sum()}')
print(f'Test MAPE for houses below $1.5M: {mape_under_1_5m:.2f}%')
```
```text
Houses above $1.5M: 62
Test MAPE for houses above $1.5M: 29.68%
Houses below $1.5M: 2939
Test MAPE for houses below $1.5M: 16.45%

```
```Python
y_final_act.describe()
```
```text
count    3.001000e+03
mean     5.016714e+05
std      3.612397e+05
min      6.250000e+04
25%      3.050000e+05
50%      4.050000e+05
75%      5.699000e+05
max      4.250000e+06
Name: latestPrice, dtype: float64
```

Our final model used a Support Vector Regressor to obtain the following scores on the test set: R-Squared of 0.7507, Mean Absolute Error of $80,180.88, and Root Mean Squared Error of $180,319.96.

The mean price of a house in the test set is about $502,000. By dividing the MAE by this, we get the Weighted Absolute Percent Error (WAPE) of 15.98%. We can also calculate the Mean Absolute Percent Error (MAPE) by taking the mean of the error of each data point, resulting in 16.73%.

The model is worse at predicting the prices of very expensive homes. This can be seen in the graph of the residuals, where the data gets substantially more spread out from the target line as the actual house price increases. Specifically, we can see that for prices greater than about $1.5 million, the model consistantly underestimates the price. This is because the price data is very right-skewed, with nearly 94% of the houses being under $1 million, while the remaining 6% range from 1 to 13 million. This made it more difficult for the model to learn how to predict more expensive houses, since there was a relatively small amount of data for a very large range of prices.

To show this analytically, we can calculate the MAPE of our predictions for houses above $1.5m and below $1.5m, getting 29.68% and 16.45% respectively. This proves that the larger residuals for more expensive houses are not balanced out by the larger prices, and in fact, the percent error does increase.

Using our permutation importance chart, we can see what features were most important for the model's predictions. There are two features of particular importance. The most important is LivingAreaSqFt, which matches our intuition, since the size of a house tends to be an important factor in its price. The second most important feature was obtained through feature extraction: dist_downtown. This was calculated using the latitude and longitude features as well as the coordinates of the austin downtown area. This was an interesting result as it demonstrates the large effect that the distance from a downtown metro area has on the price of a house.

# Visualization

![svr residual actual](images/svr_residual_actual)
Figure 2: Scatterplot of all houses in the testing dataset. The X axis is the ground truth price of the
house, and the Y axis is the residual (predicted price - actual price). Points closer to the red dashed
line represent more accurate predictions

![permutation importance](images/permutation_importance_svr)
Figure 3: The permutation importance of different features for the final model. Shows the decrease
in R2 score if that feature was randomly shuffled

# Insights and Conclusions

**Test Set Performance Summary for the Tuned SVR Model**

| Metric | Value |
|:---|---:|
| Test R² | 0.7507 |
| Mean Absolute Error (MAE) | $80,180.88 |
| Root Mean Squared Error (RMSE) | $180,319.96 |
| Weighted Absolute Percent Error (WAPE) | 15.98% |
| Mean Absolute Percent Error (MAPE) | 16.73% |
| MAPE (Homes < $1.5M) | 16.45% |
| MAPE (Homes > $1.5M) | 29.68% |

Our final model used a Support Vector Regressor to obtain the following scores on the test
set: R-Squared of 0.7507, Mean Absolute Error of $80,180.88, and Root Mean Squared Error of
$180,319.96. This means that model ultimately explains approximately 75.07% of the variation
in housing prices, with an average absolute prediction error of approximately $80,181. The larger
RMSE compared to MAE indicates that there is variance in the magnitude of errors throughout the
predictions. Specifically, there exist outliers with very large errors in the results, pushing the RMSE
up faster than the MAE.

The mean price of a house in the test set is about $502,000. By dividing the MAE by this, we get
the Weighted Absolute Percent Error (WAPE) of 15.98%. We can also calculate the Mean Absolute
Percent Error (MAPE) by taking the mean of the absolute error of each data point, resulting in
16.73%.

The model is worse at predicting the prices of very expensive homes. This can be seen in the
graph of the residuals (See Figure 2), where the data gets substantially more spread out from the
target line as the actual house price increases. Specifically, we can see that for prices greater than
about $1.5 million, the model consistently underestimates the price. This is because the price data
is very right-skewed, with nearly 94% of the houses being under $1 million, while the remaining 6%
range from 1 to 13 million. This made it more difficult for the model to learn how to predict more
expensive houses, since there was a relatively small amount of data for a very large range of prices.
To show this analytically, we can calculate the MAPE of our predictions for houses above $1.5m
and below $1.5m, getting 29.68% and 16.45% respectively. This proves that the larger residuals for
more expensive houses are not balanced out by the larger prices, and in fact, the percent error does
increase.

Using our permutation importance chart (See Figure 3), we can see what features were most
important for the model’s predictions. This is measured by determining which features have the
largest negative effect on the R^2 value when they are randomly shuffled to remove any alignment
between that feature and the target. There are two features of particular importance. The most
important is LivingAreaSqFt, which matches our intuition, since the size of a house tends to be
an important factor in its price. The second most important feature was obtained through feature
extraction: dist_downtown. This was calculated using the latitude and longitude features as well as
the coordinates of the Austin downtown area. This was an interesting result, as it demonstrates the
large effect that the distance from a downtown metro area has on the price of a house. The next
three most important features were latitude, longitude, and zip code, respectively. Together with
dist_downtown, we can see that 4 out of the top 5 features are directly related to the location of
the house. If we include the 6th most important feature, LotSizeSqFt, we can see that all of the top
6 most important features relate to either property size or location.

In general, we can conclude that housing prices can be predicted with relative accuracy solely by
their property characteristics. In particular, the size (living area and lot area) and location of the
property (distance from downtown, latitude, longitude, and zip code) are by far the most crucial for
the model’s predictions. Through our results, we found that mainstream residential properties can
be predicted well, however there is a clear limitation for high-end expensive properties. Despite this
limitation, our model manages to explain 75.07% of the variance in price, and predict a price on
average 16.73% off of the real price.

# Data Science Ethics
There are several ethical considerations associated with the dataset used in this project, the first of
which is the age of the dataset. The dataset was published in 2021 and contains historical information
that may not accurately represent the Austin housing market today. This introduces the potential for
temporal bias, as housing prices and factors influencing them have changed over time. Of particular
note, the dataset contains data obtained during the COVID-19 pandemic, covering a unique period when there were historically low mortgage interest rates, changing housing preferences, and limited
housing inventory, which contributed to significant increases in housing prices. Consequently, the
relationships between property characteristics and housing prices identified may not be the same as
today’s market. Therefore, the model should be interpreted as reflecting the housing prices at the
time the dataset was gathered vice a reliable representation of current property values. To mitigate
these limitations, future iterations of the project should incorporate more recent housing data ideally
over multiple years of listings to capture changing market conditions.

Another consideration is the source and nature of the data. The dataset was originally compiled
by Eric Pierce using real estate listing information scraped from Zillow. As a result, the accuracy
of the observations depends on the quality of the listing data. Additionally, it is important to
distinguish between advertised listing prices and the actual prices the houses sold for. The dataset’s
latestPrice variable is defined as the most recent recorded price, which should be considered during
the evaluation of the model’s predictions. Although we performed data cleaning to address quality
issues, including correcting incorrectly labeled city values, these steps cannot eliminate potential
sampling bias, missing information, or limitations in the original data collection process. Where
possible, future improvements should prioritize verified property transaction records rather than
solely utilizing listing information. This would allow the model to better reflect actual market
transactions and reduce the potential discrepancies between advertised and final sale prices.

There are also ethical considerations regarding the socioeconomic and geographic bias. Our
analysis examines relationships between housing prices and property characteristics, including ZIP
code, number of nearby schools, and property tax rates. Variables such as ZIP code can indirectly
represent socioeconomic differences between neighborhoods. For example, housing prices may be
associated to access to amenities or school availability. A machine learning model may learn these
existing socioeconomic patterns and unintentionally reinforce them through predictions. Although
the model is intended to learn statistical relationships vice desirability or socioeconomic value of
particular locations, we must acknowledge that predictive accuracy may not translate to equitable
predictions across geographic or socioeconomic groups. Therefore, the model’s predictions should
not be interpreted as an objective measure of a neighborhoods quality or as a sole basis for decisions
that could affect housing access or property valuation. To mitigate these concerns, features that
serve as proxies for socioeconomic conditions should be carefully evaluated to understand their
influence on the model’s predictions. This would help review predictive performance to ensure it is
not disproportionately driven by patterns associated with particular georgraphic or socioeconomic
groups.
