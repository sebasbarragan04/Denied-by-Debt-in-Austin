# Who Gets Denied? Mortgage Applications in Austin, 2025
Sebastian Barragan

## Introduction

The Home Mortgage Disclosure Act (HMDA) is a federal law that requires
most mortgage lenders to collect, report, and publicly disclose data on
the home loan applications they receive. The data sourced from this act
covers nearly every mortgage application in the country, including who
applied, what kind of loan they wanted, and whether they were approved
or denied.

Having worked in mortgage operations, I came into this project with my
own assumptions about what drives mortgage denials. Mainly, I expected
credit history to be the biggest factor. Rather than rely on experience
alone, I wanted to put those assumptions to the test using real
application data from the Austin market, as well as try to provide
insight into any other factors lenders should be aware of. This report
focuses on applications received in 2025 and answers three questions:

1.  How do denial rates differ by loan type and loan purpose?
2.  How does debt-to-income ratio (DTI) affect the chance of denial?
3.  What are the most common denial reasons, and do they differ by loan
    type?

Finally, I fit a logistic regression to see which factors matter most
when they are all considered together.

## Data

The data comes from the FFIEC’s HMDA Data Browser
(ffiec.cfpb.gov/data-browser), filtered to the Austin–Round Rock–San
Marcos MSA for 2025.

First we feed the data in, coming straight from the FFIEC HMDA page.

``` python
import pandas as pd

hmda = pd.read_csv('msamd_12420.csv', low_memory=False)
hmda.shape
```

    (98612, 99)

Then, we take a look at the data to understand what it includes, as well
as see if anything needs correcting.

``` python
display(hmda.head().T)

display(hmda.dtypes)
hmda.select_dtypes(exclude='number').columns
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | 0 | 1 | 2 | 3 | 4 |
|----|----|----|----|----|----|
| activity_year | 2025 | 2025 | 2025 | 2025 | 2025 |
| lei | 7H6GLXDRUGQFU57RNE97 | 7H6GLXDRUGQFU57RNE97 | 7H6GLXDRUGQFU57RNE97 | 7H6GLXDRUGQFU57RNE97 | 7H6GLXDRUGQFU57RNE97 |
| derived_msa-md | 12420 | 12420 | 12420 | 12420 | 12420 |
| state_code | TX | TX | TX | TX | TX |
| county_code | 48453.0 | 48491.0 | 48021.0 | 48453.0 | 48491.0 |
| ... | ... | ... | ... | ... | ... |
| ffiec_msa_md_median_family_income | 133800 | 133800 | 133800 | 133800 | 133800 |
| tract_to_msa_income_percentage | 75 | 92 | 71 | 155 | 92 |
| tract_owner_occupied_units | 1282 | 728 | 1156 | 496 | 728 |
| tract_one_to_four_family_homes | 1651 | 851 | 1466 | 823 | 851 |
| tract_median_age_of_housing_units | 14 | 9 | 20 | 31 | 9 |

<p>99 rows × 5 columns</p>
</div>

    activity_year                          int64
    lei                                      str
    derived_msa-md                         int64
    state_code                               str
    county_code                          float64
                                          ...   
    ffiec_msa_md_median_family_income      int64
    tract_to_msa_income_percentage         int64
    tract_owner_occupied_units             int64
    tract_one_to_four_family_homes         int64
    tract_median_age_of_housing_units      int64
    Length: 99, dtype: object

    Index(['lei', 'state_code', 'conforming_loan_limit',
           'derived_loan_product_type', 'derived_dwelling_category',
           'derived_ethnicity', 'derived_race', 'derived_sex',
           'loan_to_value_ratio', 'interest_rate', 'rate_spread',
           'total_loan_costs', 'total_points_and_fees', 'origination_charges',
           'discount_points', 'lender_credits', 'loan_term',
           'prepayment_penalty_term', 'intro_rate_period', 'property_value',
           'total_units', 'multifamily_affordable_units', 'debt_to_income_ratio',
           'applicant_age', 'co-applicant_age', 'applicant_age_above_62',
           'co-applicant_age_above_62'],
          dtype='str')

This shows a few columns as strings that should likely be numeric,
including LTV ratio, interest rates, rate spread, total loan costs,
points and fees, among others.

Not all columns are needed to answer the questions from earlier, so the
data needs to be trimmed down:

``` python
keep = ['action_taken', 'loan_type', 'loan_purpose', 'lien_status', 'debt_to_income_ratio', 'denial_reason-1', 'denial_reason-2', 'denial_reason-3', 'denial_reason-4', 'income', 'loan_amount', 'interest_rate', 'occupancy_type']

df = hmda[keep].copy()
df.dtypes
```

    action_taken              int64
    loan_type                 int64
    loan_purpose              int64
    lien_status               int64
    debt_to_income_ratio        str
    denial_reason-1           int64
    denial_reason-2         float64
    denial_reason-3         float64
    denial_reason-4         float64
    income                  float64
    loan_amount             float64
    interest_rate               str
    occupancy_type            int64
    dtype: object

I created a new dataframe that shows the relevant columns from the
original set.

Here is a breakdown of what each variable entails, per the FFIEC’s
website:

| Column | What it means | Values |
|----|----|----|
| `action_taken` | The outcome of the application | 1 = Loan originated, 2 = Approved but not accepted, 3 = Denied, 4 = Withdrawn by applicant, 5 = File closed for incompleteness, 6 = Purchased loan, 7 = Preapproval request denied, 8 = Preapproval request approved but not accepted |
| `loan_type` | Whether the loan is government-backed | 1 = Conventional, 2 = FHA insured, 3 = VA guaranteed, 4 = USDA RHS or FSA guaranteed |
| `loan_purpose` | What the loan is for | 1 = Home purchase, 2 = Home improvement, 31 = Refinancing, 32 = Cash-out refinancing, 4 = Other purpose, 5 = Not applicable |
| `lien_status` | Whether the loan is the first or a second claim on the property | 1 = First lien, 2 = Subordinate lien |
| `debt_to_income_ratio` | Applicant’s total monthly debt divided by monthly income | Ranges: \<20%, 20%-\<30%, 30%-\<36%, 50%-60%, \>60%. Exact values from 36 - 49. Also “Exempt” and NA |
| `denial_reason-1` | Main reason for denial | 1 = DTI, 2 = Employment history, 3 = Credit history, 4 = Collateral, 5 = Insufficient cash, 6 = Unverifiable information, 7 = Application incomplete, 8 = Mortgage insurance denied, 9 = Other, 10 = Not applicable, 1111 = Exempt |
| `denial_reason-2` to `-4` | Additional denial reasons, if any | Same codes 1–9 as above; blank if no additional reason |
| `income` | Gross annual income used in the credit decision | In thousands of dollars (141 = \$141,000) |
| `loan_amount` | Amount of the loan, or amount applied for | In dollars, rounded to the midpoint of a \$10,000 range (e.g., \$305,000) |
| `interest_rate` | Interest rate on the loan | Percent (e.g., 6.875). “Exempt” for some smaller lenders; blank if no loan was made |
| occupancy_type | How the property will be used | 1 = Primary residence, 2 = Second home, 3 = Investment property |

Of these variables, DTI and interest rate are originally stored as
strings. Both should ideally be numeric values, but DTI is made up of
ranges and only some exact values. Keeping these as buckets is fine
because most mortgage products will have a consumer DTI component, and
HMDA already reports low and high DTIs as ranges, so I keep those as
they are and only need to group the exact values. Thus, I will be making
a new column and adding two more buckets that include the exact value
from 36 - 49%. The cutoff between the two will be 43% - this is widely
accepted within the lending industry as a red flag and often considered
the point where DTI becomes a risk.

``` python
buckets = []
for x in df['debt_to_income_ratio']:
    if pd.isna(x) or x == 'Exempt':
        buckets.append(pd.NA)
    elif x in ['<20%', '20%-<30%', '30%-<36%', '50%-60%', '>60%']:
        buckets.append(x)
    elif int(x) <= 42:
        buckets.append('36%-42%')
    else:
        buckets.append('43%-49%')

df['dti_bucket'] = buckets

pd.crosstab(df['debt_to_income_ratio'], df['dti_bucket'], dropna=False)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

| dti_bucket | 20%-\<30% | 30%-\<36% | 36%-42% | 43%-49% | 50%-60% | \<20% | \>60% | NaN |
|----|----|----|----|----|----|----|----|----|
| debt_to_income_ratio |  |  |  |  |  |  |  |  |
| 20%-\<30% | 8140 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 30%-\<36% | 0 | 8400 | 0 | 0 | 0 | 0 | 0 | 0 |
| 36 | 0 | 0 | 1662 | 0 | 0 | 0 | 0 | 0 |
| 37 | 0 | 0 | 1672 | 0 | 0 | 0 | 0 | 0 |
| 38 | 0 | 0 | 1828 | 0 | 0 | 0 | 0 | 0 |
| 39 | 0 | 0 | 1810 | 0 | 0 | 0 | 0 | 0 |
| 40 | 0 | 0 | 2025 | 0 | 0 | 0 | 0 | 0 |
| 41 | 0 | 0 | 2100 | 0 | 0 | 0 | 0 | 0 |
| 42 | 0 | 0 | 2276 | 0 | 0 | 0 | 0 | 0 |
| 43 | 0 | 0 | 0 | 2146 | 0 | 0 | 0 | 0 |
| 44 | 0 | 0 | 0 | 2418 | 0 | 0 | 0 | 0 |
| 45 | 0 | 0 | 0 | 1938 | 0 | 0 | 0 | 0 |
| 46 | 0 | 0 | 0 | 1871 | 0 | 0 | 0 | 0 |
| 47 | 0 | 0 | 0 | 1848 | 0 | 0 | 0 | 0 |
| 48 | 0 | 0 | 0 | 2022 | 0 | 0 | 0 | 0 |
| 49 | 0 | 0 | 0 | 2917 | 0 | 0 | 0 | 0 |
| 50%-60% | 0 | 0 | 0 | 0 | 6281 | 0 | 0 | 0 |
| \<20% | 0 | 0 | 0 | 0 | 0 | 3247 | 0 | 0 |
| \>60% | 0 | 0 | 0 | 0 | 0 | 0 | 4070 | 0 |
| Exempt | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1028 |
| NaN | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 38913 |

</div>

The for loop above standardizes the DTI column into consistent buckets.
Missing and exempt values are set to null. Ranges already provided are
kept as their own buckets. The exact values reported between 36% and 49%
are converted from text to integers so they can be compared, then
grouped into 36%–42% and 43%–49%, split at the 43% threshold.

The crosstabulation helps us confirm that all DTI values from the
original dataset are grouped correctly.

Next, we update the interest rate column to be numeric. Before doing so,
we must convert any ‘Exempt’ values to nulls so there is no text in the
column:

``` python
df['interest_rate'] = df['interest_rate'].replace('Exempt', pd.NA)

df['interest_rate'] = pd.to_numeric(df['interest_rate'])

df.dtypes
```

    action_taken              int64
    loan_type                 int64
    loan_purpose              int64
    lien_status               int64
    debt_to_income_ratio        str
    denial_reason-1           int64
    denial_reason-2         float64
    denial_reason-3         float64
    denial_reason-4         float64
    income                  float64
    loan_amount             float64
    interest_rate           float64
    occupancy_type            int64
    dti_bucket                  str
    dtype: object

To clean the data a bit more and get it ready to answer the questions, I
first want to count the applications by outcome to see what’s in the
data (how many loans belong to each loan decision code). Then, I’ll
create a new data frame, `apps`, that only includes applications that
resulted in a firm decision: loan was approved and closed (code 1), loan
was approved but borrower walked (code 2, still an approval), and loan
was denied (code 3).

``` python
display(df['action_taken'].value_counts().sort_index())

apps = df[(df['action_taken'].isin([1,2,3])) & (df['lien_status'] == 1)].copy()

display(apps.head())
apps.shape
```

    action_taken
    1    47504
    2     2860
    3    13308
    4    13037
    5     4702
    6    16959
    7       56
    8      186
    Name: count, dtype: int64

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | action_taken | loan_type | loan_purpose | lien_status | debt_to_income_ratio | denial_reason-1 | denial_reason-2 | denial_reason-3 | denial_reason-4 | income | loan_amount | interest_rate | occupancy_type | dti_bucket |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 12 | 3 | 1 | 1 | 1 | \>60% | 1 | NaN | NaN | NaN | 39.0 | 225000.0 | NaN | 1 | \>60% |
| 13 | 1 | 1 | 1 | 1 | 30%-\<36% | 10 | NaN | NaN | NaN | 86.0 | 75000.0 | 4.25 | 1 | 30%-\<36% |
| 14 | 3 | 1 | 1 | 1 | NaN | 9 | NaN | NaN | NaN | 230.0 | 345000.0 | NaN | 1 | NaN |
| 18 | 1 | 1 | 1 | 1 | NaN | 10 | NaN | NaN | NaN | NaN | 14405000.0 | 2.75 | 1 | NaN |
| 19 | 3 | 1 | 1 | 1 | NaN | 9 | NaN | NaN | NaN | NaN | 205000.0 | NaN | 1 | NaN |

</div>

    (53754, 14)

The second line includes a filter for lien status, keeping only
first-lien positions. Second liens, such as home equity loans and
HELOCs, are a different product with different underwriting and much
higher denial rates. Nearly all FHA and VA loans are first liens, so
keeping second liens would make conventional loans look riskier than
they are. Filtering to first liens makes the comparison fair.

The last two lines of code show the newly created data frame and its
shape, showing how many rows are left after trimming the data, leaving
53,754 of the original 98,612 applications.

To answer the first question, how do denial rates differ by loan type
and loan purpose, I will add a flag for all denials. The code below
returns a 1 if a loan was denied and a 0 if the loan was
originated/approved but never closed. This is then added to the apps
data frame as a new column.

``` python
apps['denied'] = (apps['action_taken'] == 3).astype(int)

overall_rate = apps['denied'].mean()*100

print(round(overall_rate, 1))
```

    17.1

Taking the mean of the `denied` column shows that about 17.1% of decided
first-lien applications were denied.

To make the results easier to read, I will replace the numeric codes for
loan type, loan purpose, and occupancy type with their labels from the
HMDA data dictionary. Each dictionary below acts as a translation list,
matching each code to its meaning, and .replace() swaps every code in
the column for its label.

It’s worth noting that occupancy type was not part of my original
selection of columns. I added it after my first round of analysis in
this section, when I noticed that applicants with very low DTI were
being denied at an unexpectedly high rate, and that a larger share of
those applications were for investment properties. Including occupancy
type lets me test whether property use helps explain those denials in
the regression later on (this is a nice personal plus since I
specialized in investment properties when working, so it’s interesting
to get to look into this specific scenario).

``` python
loan_type_map = {1: 'Conventional', 2: 'FHA', 3: 'VA', 4: 'USDA'}

loan_purpose_map = {1: 'Home purchase', 2: 'Home improvement', 31: 'Refinance',
                    32: 'Cash-out refinance', 4: 'Other', 5: 'Not applicable'}

occupancy_map = {1: 'Primary residence', 2: 'Second home', 3: 'Investment property'}

apps['loan_type'] = apps['loan_type'].replace(loan_type_map)
apps['loan_purpose'] = apps['loan_purpose'].replace(loan_purpose_map)
apps['occupancy_type'] = apps['occupancy_type'].replace(occupancy_map)

display(apps['loan_type'].value_counts())
display(apps['loan_purpose'].value_counts())
apps['occupancy_type'].value_counts()
```

    loan_type
    Conventional    40356
    FHA              8678
    VA               4341
    USDA              379
    Name: count, dtype: int64

    loan_purpose
    Home purchase         38649
    Refinance              7852
    Cash-out refinance     4889
    Other                  1441
    Home improvement        865
    Not applicable           58
    Name: count, dtype: int64

    occupancy_type
    Primary residence      48168
    Investment property     4983
    Second home              603
    Name: count, dtype: int64

The counts above confirm that every code was translated, since no
numbers remain in either column. Conventional loans make up the large
majority of applications, followed by FHA and VA.

Next, I will set the DTI buckets in order from lowest to highest to ease
the rest of the analysis.

``` python
dti_order = ['<20%', '20%-<30%', '30%-<36%', '36%-42%', '43%-49%', '50%-60%', '>60%']

apps['dti_bucket'] = pd.Categorical(apps['dti_bucket'], categories=dti_order, ordered=True)

apps['dti_bucket'].value_counts(sort=False)
```

    dti_bucket
    <20%         2650
    20%-<30%     6904
    30%-<36%     7077
    36%-42%     11297
    43%-49%     13039
    50%-60%      5097
    >60%         2760
    Name: count, dtype: int64

The buckets now appear in order from lowest to highest DTI.

To answer the third question, what the most common denial reasons are, I
will first create a separate data frame with only denied applications,
since approved loans don’t have denial reasons. I will also reset the
index, which turns each application’s row number into its own column.
This gives every application an ID I can track in the next step.

``` python
denials = apps[apps['denied'] == 1].copy()
denials = denials.reset_index()

len(denials)
```

    9197

This leaves 9,197 denied applications.

In this dataset, lenders can report up to four denial reasons per
application, spread across four separate columns. To count all of them
together, I want to reshape the data by melting the data frame. This
stacks the four reason columns into a single column, so each row
represents one reason for one application. The application ID and loan
type are kept on every row so reasons can still be traced back to their
application and compared across loan types.

``` python
reason_cols = ['denial_reason-1', 'denial_reason-2', 'denial_reason-3', 'denial_reason-4']

reasons = denials.melt(id_vars=['index', 'loan_type'],
                       value_vars=reason_cols,
                       var_name='reason_slot',
                       value_name='reason_code')

display(reasons.head())
reasons.shape
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | index | loan_type    | reason_slot     | reason_code |
|-----|-------|--------------|-----------------|-------------|
| 0   | 12    | Conventional | denial_reason-1 | 1.0         |
| 1   | 14    | Conventional | denial_reason-1 | 9.0         |
| 2   | 19    | Conventional | denial_reason-1 | 9.0         |
| 3   | 20    | Conventional | denial_reason-1 | 9.0         |
| 4   | 24    | Conventional | denial_reason-1 | 1.0         |

</div>

    (36788, 4)

The new data frame has exactly four times as many rows as the denials
data frame, one row for each reason slot of each application.

Most applications only list one or two reasons, so many of the new rows
are empty. I will remove those blank rows, along with code 10 (not
applicable) and code 1111 (exempt), since neither is an actual denial
reason.

``` python
reasons = reasons[reasons['reason_code'].isin([1, 2, 3, 4, 5, 6, 7, 8, 9])]

reasons.shape
```

    (11932, 4)

What remains is one row for every actual reason given for a denial.

As with loan type and purpose, I will now replace the reason codes with
their labels from the data dictionary.

``` python
reason_map = {1: 'Debt-to-income ratio', 2: 'Employment history', 3: 'Credit history',
              4: 'Collateral', 5: 'Insufficient cash', 6: 'Unverifiable information',
              7: 'Application incomplete', 8: 'Mortgage insurance denied', 9: 'Other'}

reasons['reason'] = reasons['reason_code'].replace(reason_map)

reasons['reason'].value_counts()
```

    reason
    Debt-to-income ratio         3626
    Credit history               2494
    Other                        1413
    Collateral                   1262
    Application incomplete       1054
    Insufficient cash            1024
    Unverifiable information      800
    Employment history            255
    Mortgage insurance denied       4
    Name: count, dtype: int64

To see the share of denials corresponding to each reason, I will divide
the count for each by the total number of denials:

``` python
reasons['reason'].value_counts() / len(denials)
```

    reason
    Debt-to-income ratio         0.394259
    Credit history               0.271175
    Other                        0.153637
    Collateral                   0.137219
    Application incomplete       0.114603
    Insufficient cash            0.111341
    Unverifiable information     0.086985
    Employment history           0.027726
    Mortgage insurance denied    0.000435
    Name: count, dtype: float64

Debt-to-income ratio is the most common denial reason at about 39% of
denials, followed by credit history at about 27%.

I noticed that these numbers add up to more than 100%. This is because
lenders can list more than one reason per application, which is why we
had several denial reasons to begin with.

## Methods

With the data cleaned, we can now answer each question using the `apps`
data frame of 53,754 decided first-lien applications.

For the first two questions, we need to calculate denial rates by group.
Because the `denied` column is 1 for denied applications and 0 for
approved ones, the mean of that column within any group is that group’s
denial rate. Each rate will be compared against the **overall denial
rate of 17.1%** we saw earlier.

For the third question, I plan to use the reshaped `reasons` data frame
and divide the number of times each reason was cited by the total number
of denied applications. This gives the share of denials that cited each
reason, both overall and by loan type.

Finally, we will build a logistic regression, a model that estimates the
probability of a yes/no outcome from several factors at once. The
regression separates the effect of each factor while holding the others
constant.

## Results

### Question 1: How do denial rates differ by loan type and loan purpose?

To compare denial rates across groups, I will group the applications by
loan type and take the mean of the denied column (giving us the
respective denial rates). I also include the number (count) of
applications in each group, so it’s clear how much data each rate is
based on.

``` python
apps.groupby('loan_type')['denied'].agg(['mean', 'count']).sort_values('mean', ascending=False)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|              | mean     | count |
|--------------|----------|-------|
| loan_type    |          |       |
| Conventional | 0.181485 | 40356 |
| FHA          | 0.153607 | 8678  |
| USDA         | 0.126649 | 379   |
| VA           | 0.113338 | 4341  |

</div>

Conventional loans have the highest denial rate at about 18.1%, followed
by FHA at 15.4%, USDA at 12.7%, and VA at 11.3%. USDA is based on only
379 applications, so its rate is less reliable than the others.

I want to make a visualization to better illustrate these results. I
will make a table for these denial rates and turn them into percentages,
then display them as a bar chart. I will also include a dashed line
marking the overall denial rate of 17.1% to compare these results with
what we saw earlier for all loans.

``` python
import seaborn as sns
import matplotlib.pyplot as plt

type_rates = apps.groupby('loan_type')['denied'].mean().sort_values(ascending=False).reset_index()
type_rates['denied'] = type_rates['denied'] * 100

sns.barplot(data=type_rates, x='loan_type', y='denied', color='steelblue')
plt.axhline(apps['denied'].mean() * 100, color='gray', linestyle='--', linewidth=1)
plt.title('Denial rate by loan type')
plt.xlabel('')
plt.ylabel('Denial rate (%)')
sns.despine()
plt.show()
```

![](readme_files/figure-commonmark/cell-17-output-1.png)

Even after limiting the data to first liens, conventional loans are
denied more often than government-backed loans. One likely reason is
that FHA, VA, and USDA loans are built for borrowers who might not
qualify for conventional financing, with lower down payment and credit
requirements. Conventional applicants who fall short of stricter
guidelines are more likely to be denied outright.

Now I’ll repeat the same steps for loan purpose:

``` python
apps.groupby('loan_purpose')['denied'].agg(['mean', 'count']).sort_values('mean', ascending=False)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|                    | mean     | count |
|--------------------|----------|-------|
| loan_purpose       |          |       |
| Home improvement   | 0.380347 | 865   |
| Other              | 0.355309 | 1441  |
| Cash-out refinance | 0.289016 | 4889  |
| Refinance          | 0.231279 | 7852  |
| Home purchase      | 0.132604 | 38649 |
| Not applicable     | 0.034483 | 58    |

</div>

``` python
purpose_rates = apps.groupby('loan_purpose')['denied'].mean().sort_values(ascending=False).reset_index()
purpose_rates['denied'] = purpose_rates['denied'] * 100

sns.barplot(data=purpose_rates, x='denied', y='loan_purpose', color='steelblue')
plt.axvline(apps['denied'].mean() * 100, color='gray', linestyle='--', linewidth=1)
plt.title('Denial rate by loan purpose')
plt.xlabel('Denial rate (%)')
plt.ylabel('')
sns.despine()
plt.show()
```

![](readme_files/figure-commonmark/cell-19-output-1.png)

Home purchases have by far the lowest denial rate at about 13.3%, while
refinances (23.1%), cash-out refinances (28.9%), and home improvement
loans (38.0%) are denied much more often. Purchase applicants usually
come in pre-qualified and are motivated to get to closing, while
refinance and cash-out applicants are often testing whether they qualify
and may shop around other lenders, especially when rates are high. The
“Not applicable” group has only 58 applications, so its rate doesn’t
tell much of a story.

### Question 2: How does DTI affect the chance of denial?

Debt-to-income ratio measures how much of a borrower’s monthly income
already goes toward debt payments. It’s one of the main measures lenders
use to judge whether a borrower can afford a new loan. To see how it
relates to denial, I will group the applications by the DTI buckets
created earlier and take the mean of the denied column, the same way as
in Question 1.

``` python
apps.groupby('dti_bucket', observed=False)['denied'].agg(['mean', 'count'])
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|            | mean     | count |
|------------|----------|-------|
| dti_bucket |          |       |
| \<20%      | 0.210566 | 2650  |
| 20%-\<30%  | 0.098204 | 6904  |
| 30%-\<36%  | 0.085771 | 7077  |
| 36%-42%    | 0.092857 | 11297 |
| 43%-49%    | 0.105453 | 13039 |
| 50%-60%    | 0.283304 | 5097  |
| \>60%      | 0.854348 | 2760  |

</div>

Denial rates stay low and fairly flat between 20% and 49% DTI, ranging
from about 9% to 11%. At 50% the rate jumps sharply, to 28% for the
50%–60% bucket and 85% for applicants above 60%.

Now to visualize these results. Unlike the charts in Question 1, the
bars are not sorted by height, so the DTI buckets stay in order from
left to right. As before, the dashed line marks the overall denial rate
of 17.1%.

``` python
dti_rates = apps.groupby('dti_bucket', observed=False)['denied'].mean().reset_index()

dti_rates['denied'] = dti_rates['denied'] * 100

plt.figure(figsize=(7, 4))
sns.barplot(data=dti_rates, x='dti_bucket', y='denied', color='steelblue')
plt.axhline(overall_rate, color='gray', linestyle='--', linewidth=1)
plt.title('Denial rate by debt-to-income ratio')
plt.xlabel('Debt-to-income ratio')
plt.ylabel('Denial rate (%)')
sns.despine()
plt.show()
```

![](readme_files/figure-commonmark/cell-21-output-1.png)

Keeping buckets in order shows the effects of DTI nicely: applicants
between 20% and 49% DTI are denied at similar, low rates, then there is
a dramatic spike once DTI reaches 50%. This aligns nicely with industry
practice: DTIs over the 45%-50% mark are usually subject to harsher
underwriting, so denial rates being higher makes sense.

One unexpected result is that applicants with DTI below 20% are denied
at about 21%, more than double the rate of applicants in the 20% to 49%
range. A low DTI should make a borrower look safer, so these denials are
likely driven by other factors, such as credit history, or the property
being an investment property rather than a primary residence. The count
for loans with a DTI \<20% and those \>60%, however, are almost
identical, but the denial rates for the latter are over 4x larger than
the former. So low DTI still beats high DTI. The surprise is that it
doesn’t beat the middle range. We will dive deeper into this in the
regression section later on.

### Question 3: What are the most common denial reasons, and do they differ by loan type?

To answer this question, we need to see how often each denial reason was
chosen. To do this, I will use the `reasons` data frame from earlier and
divide the count of each reason by the total number of denied apps.

``` python
reason_share = (reasons['reason'].value_counts() / len(denials) * 100).reset_index()
reason_share.columns = ['reason', 'share']
reason_share.round(1)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | reason                    | share |
|-----|---------------------------|-------|
| 0   | Debt-to-income ratio      | 39.4  |
| 1   | Credit history            | 27.1  |
| 2   | Other                     | 15.4  |
| 3   | Collateral                | 13.7  |
| 4   | Application incomplete    | 11.5  |
| 5   | Insufficient cash         | 11.1  |
| 6   | Unverifiable information  | 8.7   |
| 7   | Employment history        | 2.8   |
| 8   | Mortgage insurance denied | 0.0   |

</div>

The new data frame above only keeps the `reason` and `share` columns to
help us focus on this subset of information.

Debt-to-income ratio is the most common denial reason, cited in about
39% of denials, followed by credit history at about 27%. Again, because
lenders can list more than one reason per application, these percentages
add up to more than 100%.

Let’s take a look at these side by side:

``` python
sns.barplot(data=reason_share, x='share', y='reason', color='steelblue')
plt.title('Share of denials citing each reason')
plt.xlabel('% of denied applications')
plt.ylabel('')
sns.despine()
plt.show()
```

![](readme_files/figure-commonmark/cell-23-output-1.png)

Coming from mortgage operations, I expected credit history to be the
leading reason for denial. Instead, DTI is cited far more often, which
lines up with the sharp DTI cliff found in Question 2.

Similarly, to see whether denial reasons differ by loan type, I will now
count each reason within each loan type and divide by that loan type’s
number of denials.

``` python
reasons_by_type = pd.crosstab(reasons['reason'], reasons['loan_type']) / denials['loan_type'].value_counts() * 100
reasons_by_type.round(1)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

| loan_type                 | Conventional | FHA  | USDA | VA   |
|---------------------------|--------------|------|------|------|
| reason                    |              |      |      |      |
| Application incomplete    | 11.2         | 10.8 | 8.3  | 17.5 |
| Collateral                | 15.9         | 5.5  | 4.2  | 4.1  |
| Credit history            | 28.2         | 21.3 | 16.7 | 27.2 |
| Debt-to-income ratio      | 38.7         | 46.7 | 66.7 | 27.8 |
| Employment history        | 2.5          | 3.3  | 4.2  | 4.7  |
| Insufficient cash         | 11.5         | 11.8 | 6.2  | 4.1  |
| Mortgage insurance denied | 0.0          | 0.1  | 0.0  | 0.2  |
| Other                     | 15.3         | 11.4 | 6.2  | 28.5 |
| Unverifiable information  | 8.7          | 9.2  | 10.4 | 7.1  |

</div>

DTI is the leading denial reason across nearly every loan type, cited in
about 39% of conventional denials, 47% of FHA denials, and 67% of USDA
denials. Credit history is consistently the second biggest factor, cited
in roughly 21% to 28% of denials depending on loan type. VA is the
exception, with denials split almost evenly between DTI, credit history,
and “other.”

The USDA figure stands out, but it should be read carefully. It means
two out of three *denied* USDA applicants were turned down at least
partly for DTI, not that two out of three USDA applicants are denied.
USDA’s overall denial rate is actually one of the lowest, at 12.7%. The
program is designed for low-to-moderate income borrowers and caps
household income, so its applicants tend to have less room in their
budgets, which in turn pushes their DTI higher. Since DTI includes the
proposed mortgage payment, these borrowers aren’t necessarily taking on
unusual amounts of debt. In a high-cost market like Austin, the new
house payment alone can push them past the limit. That said, this is
based on only 48 denials, so the pattern may not be conclusive.

### Regression: Which factors are actually able to predict denials?

The charts above look at one factor at a time, which can be misleading.
For example, FHA applicants may differ from conventional applicants in
income, DTI, and loan purpose, so comparing their denial rates directly
mixes all of those differences together. To separate the effect of each
factor, I will use a logistic regression, taking advantage of the fact
that we have a yes/no scenario to work with (was the loan denied or
not?).

The model only uses information available before the lender makes a
decision. Interest rate is left out because it’s missing for nearly all
denied applications, since denied loans never receive a rate. Including
it would let the model “predict” denials from information that only
exists after the decision. Denial reasons are left out for the same
reason. Race, ethnicity, sex, and age are also excluded, since fair
lending laws prohibit lenders from using them in credit decisions.

First, I will make a separate data frame with only the columns the model
needs and drop rows with missing values.

``` python
model_df = apps[['denied', 'dti_bucket', 'loan_type', 'loan_purpose',
                 'occupancy_type', 'income', 'loan_amount']].dropna().copy()

len(model_df)
```

    48609

Income and loan amount contain some extreme values that would distort
the model. The summary below shows the full range of both columns, along
with the 1st and 99th percentiles.

``` python
display(model_df[['income', 'loan_amount']].describe(percentiles=[0.01, 0.99]).round(1))

print('Applications with zero or negative income:', (model_df['income'] <= 0).sum())
print('"Not applicable" loan purpose applications:', (model_df['loan_purpose'] == 'Not applicable').sum())
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|       | income  | loan_amount |
|-------|---------|-------------|
| count | 48609.0 | 48609.0     |
| mean  | 194.6   | 417393.4    |
| std   | 325.8   | 358349.7    |
| min   | -3330.0 | 5000.0      |
| 1%    | 7.0     | 45000.0     |
| 99%   | 1085.8  | 1805000.0   |
| max   | 22227.0 | 12575000.0  |

</div>

    Applications with zero or negative income: 439
    "Not applicable" loan purpose applications: 5

Income ranges from -\$3.3 million to \$22.2 million (income is stored in
thousands), and 439 applications report zero or negative income, which
isn’t possible for a real applicant. Loan amounts reach \$12.6 million,
far above the 99th percentile of about \$1.8 million. To keep these
values from distorting the model, I will drop applications with zero or
negative income, as well as the top 1% of incomes and loan amounts. I
will also drop the 5 “Not applicable” loan purpose applications, since
that group is too small to estimate reliably.

``` python
model_df = model_df[model_df['income'] > 0]

income_cap = model_df['income'].quantile(0.99)
loan_cap = model_df['loan_amount'].quantile(0.99)

model_df = model_df[(model_df['income'] <= income_cap) & (model_df['loan_amount'] <= loan_cap)]
model_df = model_df[model_df['loan_purpose'] != 'Not applicable']

len(model_df)
```

    47365

This leaves 47,365 applications for the model.

I want to convert income and loan amount into units of \$100,000 to make
their interpretation easier (the original data set had them at different
values). Income is stored in thousands, so I divide it by 100, and loan
amount is stored in dollars, so I divide it by 100,000.

``` python
model_df['income_100k'] = model_df['income'] / 100
model_df['loan_100k'] = model_df['loan_amount'] / 100000
```

After converting the categories into dummy variables, one category from
each group has to be left out to serve as the baseline that the others
are compared against. I’ll drop 30%–\<36% DTI (the bucket with the
lowest denial rate), conventional loans, home purchases, and primary
residences. Finally, `sm.add_constant()` adds the intercept.

``` python
import statsmodels.api as sm

X = pd.get_dummies(model_df[['dti_bucket', 'loan_type', 'loan_purpose', 'occupancy_type',
                             'income_100k', 'loan_100k']], dtype=int)

X = X.drop(columns=['dti_bucket_30%-<36%', 'loan_type_Conventional',
                    'loan_purpose_Home purchase', 'occupancy_type_Primary residence'])

X = sm.add_constant(X)
y = model_df['denied']

X.columns
```

    Index(['const', 'income_100k', 'loan_100k', 'dti_bucket_<20%',
           'dti_bucket_20%-<30%', 'dti_bucket_36%-42%', 'dti_bucket_43%-49%',
           'dti_bucket_50%-60%', 'dti_bucket_>60%', 'loan_type_FHA',
           'loan_type_USDA', 'loan_type_VA', 'loan_purpose_Cash-out refinance',
           'loan_purpose_Home improvement', 'loan_purpose_Other',
           'loan_purpose_Refinance', 'occupancy_type_Investment property',
           'occupancy_type_Second home'],
          dtype='str')

``` python
model = sm.Logit(y, X).fit()
model.summary2()
```

    Optimization terminated successfully.
             Current function value: 0.327480
             Iterations 7

|                     |                  |                   |            |
|---------------------|------------------|-------------------|------------|
| Model:              | Logit            | Method:           | MLE        |
| Dependent Variable: | denied           | Pseudo R-squared: | 0.262      |
| Date:               | 2026-12-07 06:40 | AIC:              | 31058.1611 |
| No. Observations:   | 47365            | BIC:              | 31215.9426 |
| Df Model:           | 17               | Log-Likelihood:   | -15511.    |
| Df Residuals:       | 47347            | LL-Null:          | -21029.    |
| Converged:          | 1.0000           | LLR p-value:      | 0.0000     |
| No. Iterations:     | 7.0000           | Scale:            | 1.0000     |

|  |  |  |  |  |  |  |
|----|----|----|----|----|----|----|
|  | Coef. | Std.Err. | z | P\>\|z\| | \[0.025 | 0.975\] |
| const | -1.6658 | 0.0549 | -30.3229 | 0.0000 | -1.7735 | -1.5581 |
| income_100k | -0.1480 | 0.0217 | -6.8150 | 0.0000 | -0.1906 | -0.1055 |
| loan_100k | -0.1628 | 0.0107 | -15.1792 | 0.0000 | -0.1838 | -0.1418 |
| dti_bucket\_\<20% | 0.6451 | 0.0786 | 8.2045 | 0.0000 | 0.4910 | 0.7992 |
| dti_bucket_20%-\<30% | 0.0767 | 0.0609 | 1.2608 | 0.2074 | -0.0426 | 0.1960 |
| dti_bucket_36%-42% | 0.1061 | 0.0551 | 1.9240 | 0.0544 | -0.0020 | 0.2142 |
| dti_bucket_43%-49% | 0.2486 | 0.0532 | 4.6695 | 0.0000 | 0.1442 | 0.3529 |
| dti_bucket_50%-60% | 2.0428 | 0.0616 | 33.1655 | 0.0000 | 1.9221 | 2.1635 |
| dti_bucket\_\>60% | 4.6197 | 0.0817 | 56.5310 | 0.0000 | 4.4596 | 4.7799 |
| loan_type_FHA | -1.0174 | 0.0513 | -19.8131 | 0.0000 | -1.1180 | -0.9167 |
| loan_type_USDA | -0.3047 | 0.1909 | -1.5966 | 0.1103 | -0.6788 | 0.0693 |
| loan_type_VA | -1.7090 | 0.0824 | -20.7328 | 0.0000 | -1.8705 | -1.5474 |
| loan_purpose_Cash-out refinance | 0.6701 | 0.0473 | 14.1694 | 0.0000 | 0.5774 | 0.7628 |
| loan_purpose_Home improvement | 0.9311 | 0.0937 | 9.9390 | 0.0000 | 0.7475 | 1.1147 |
| loan_purpose_Other | 0.9104 | 0.0776 | 11.7259 | 0.0000 | 0.7582 | 1.0625 |
| loan_purpose_Refinance | 0.9842 | 0.0430 | 22.9081 | 0.0000 | 0.9000 | 1.0684 |
| occupancy_type_Investment property | -0.1489 | 0.0703 | -2.1188 | 0.0341 | -0.2866 | -0.0112 |
| occupancy_type_Second home | 0.2337 | 0.1516 | 1.5408 | 0.1234 | -0.0636 | 0.5309 |

<br/>

To read the table, each coefficient shows how a factor affects the
chance of denial compared to the baseline. A positive coefficient means
the factor makes denial more likely, and a negative coefficient makes it
less likely. The larger the number, the bigger the effect. A p-value
(P\>\|z\|) below 0.05 means the effect is statistically significant, so
it’s unlikely to be due to chance.

Now to interpret the results:

**DTI is the strongest predictor of denial.** The two highest DTI
buckets have by far the largest coefficients in the model: 2.04 for
50%–60% and 4.62 for above 60%. Between 20% and 42%, DTI has no
significant effect compared to the baseline, and 43%–49% only has a
small one. This confirms the cliff from Question 2: DTI barely matters
until it crosses 50%, and then it dominates.

**Government-backed loans are less likely to be denied.** FHA and VA
both have large, significant negative coefficients, meaning their
applicants are less likely to be denied than conventional applicants
even when DTI, loan purpose, income, and loan amount are the same.
USDA’s effect is not significant, likely because there are only a few
hundred USDA applications.

**Refinances and other non-purchase loans are more likely to be
denied.** Every loan purpose has a significant positive coefficient
compared to home purchases, with refinances and home improvement loans
showing the largest effects. This is likely because refinances, and
cash-out refinances in particular, carry more risk for the lender. A
cash-out refinance increases the borrower’s debt against the same
property, and refinance decisions rely heavily on the current appraised
value, which is largely subjective, rather than a purchase price. For
investment properties, lenders also look closely at how the borrower
plans to use the cash and repay the loan.

**Higher income and larger loans slightly lower the chance of denial.**
Both coefficients are negative and significant, but small. Applicants
who qualify for larger loans tend to have stronger finances overall.

**Occupancy type doesn’t explain the low-DTI denials.** Despite my
assumptions, investment properties have a small negative coefficient,
meaning they’re slightly *less* likely to be denied than primary
residences, not more. Meanwhile, DTI below 20% still has a significant
positive coefficient (0.65) even after accounting for occupancy and
every other factor in the model. The significance means the higher
denial rate for this group is real and not due to chance, but it doesn’t
explain why. Since low DTI on its own should make a borrower safer, the
coefficient is likely capturing something that tends to come with low
DTI but isn’t one of the model’s inputs. I would say credit history is
the most likely candidate, given that it’s the second most cited denial
reason overall (I will dive deeper into credit history later).

**The model explains part of the story, not all of it.** The pseudo
R-squared of 0.26 means the model captures a meaningful share of what
drives denials, but most of the variation is left unexplained.

## Discussion

**DTI is the single biggest driver of mortgage denials in Austin.**
Denial rates stay flat at around 9% to 11% for applicants between 20%
and 49% DTI, then jump to 28% at 50%–60% and 85% above 60%. The
regression confirms that DTI has by far the largest effect of any
factor, and DTI is also the most commonly cited denial reason, appearing
in 39% of denials. Coming from mortgage operations, I expected credit
history to play the leading role, but the data points to affordability
as the main barrier.

**Government-backed loans and home purchases are denied least often.**
FHA and VA applicants are less likely to be denied than conventional
applicants, even after accounting for DTI, income, and loan purpose.
Refinances, cash-out refinances, and home improvement loans are denied
far more often than purchases.

**Some denials can’t be explained with public data.** Applicants with
DTI below 20% are denied at more than double the rate of applicants in
the middle range, and the regression shows this isn’t explained by
occupancy type or any other factor in the model. Since credit history is
cited in 27% of denials, credit quality is the most likely explanation,
but it can’t be tested directly.

### Limitations

- **No credit scores.** Lenders report them under HMDA, but they are
  removed from the public data for privacy. This is likely why the
  regression explains only part of the variation in denials (pseudo
  R-squared of 0.26). Throughout the report, I have pointed to credit
  history as the most likely explanation for the denials the model can’t
  account for, especially among low-DTI applicants. When the time came
  to draw conclusions from the data, however, there was no way to
  confirm this without access to credit data. This hinders the analysis
  for this kind of data - it doesn’t make it obsolete, but it certainly
  prevents it from reaching its highest potential. It’s worth keeping in
  mind that “credit history” can mean a variety of things, ranging from
  previous mortgage lates that may disqualify an application, a low
  credit score, collection accounts for other credit lines, among many
  others.
- **Austin, 2025 only.** These results may not hold in other markets or
  interest rate environments. The national data set was much larger and
  could provide interesting insights, but the exercise for the Austin
  market works well to illustrate the point.
- **First liens only.** Home equity loans and HELOCs were excluded, so
  these findings apply to first mortgages.
- **Self-reported denial reasons.** Lenders choose which reasons to
  list, and “Other” is the third most common, so the reasons don’t
  capture every factor behind a decision.

### Next steps

The natural next step would be to repeat this analysis with data that
includes credit scores, to test whether credit explains the low-DTI
denials. Comparing Austin to other metro areas, or 2025 to earlier years
with different interest rates, would also show whether these patterns
are specific to this market.
