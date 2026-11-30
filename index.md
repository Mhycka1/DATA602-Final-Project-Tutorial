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

IDK WHAT'S GONNA BE THE FINAL THING FOR DATA CLEANING

Now to transform the dataset to a suitable format for analysis we first import pandas and kagglehub in order to download the dataset. Following this download we convert it into a dataframe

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
(15171, 47)
```Python
data_df.columns
```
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

```Python
data_df.info()
```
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

We can see above from info() that all the columns have 15171 values except for the description column which is missing two. This is however inconsequential to our analysis so we will neither remove or fill in these missing descriptions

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

Now as a result of this we discover that there's a house that has its city listed as 'road' when the city is Austin. We update this and then recalulate statistics



