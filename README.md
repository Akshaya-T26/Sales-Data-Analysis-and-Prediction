# Sales Data Analysis and Prediction

## Project Overview

This project focuses on analyzing business sales data to identify sales trends, evaluate profitability, and predict sales using machine learning techniques.

Python is used for data analysis and predictive modelling, Microsoft Excel for PivotTable analysis and dashboard creation, and Microsoft Power BI for interactive business intelligence and visualization.

## Objectives

- Clean and preprocess the sales dataset.
- Perform Exploratory Data Analysis (EDA).
- Analyze sales and profit across products, countries, and customer segments.
- Develop a machine learning model to predict sales.
- Create dashboards using Microsoft Excel and Power BI.
- Generate meaningful business insights and recommendations.

## Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn
- Microsoft Excel
- Microsoft Power BI
- DAX

## Dataset Description

- **Total Records:** 700
- **Total Columns:** 17
- **Date Range:** September 2013 – December 2014
- **Dataset Format:** Excel

## Project Structure

```text
Sales-Data-Analysis-and-Prediction/
│
├── data/
│   └── Sample_Sales_Data.xlsx
│
├── python/
│   └── sales_analysis.py
│
├── excel/
│   └── Sales_Analysis_Dashboard.xlsx
│
├── powerbi/
│   └── Sales_Performance_Dashboard.pbix
│
├── reports/
│   ├── Sales_Analysis_Final_Report.docx
│   └── Sales_Analysis_Final_Report.pdf
│
└── outputs/
    ├── cleaned_sales_data.csv
    ├── analysis_summary.txt
    ├── sales_predictions.csv
    ├── feature_importance.csv
    └── Generated charts and analysis files
```

## Key Findings

- **Total Sales:** 118,726,350.26
- **Total Profit:** 16,893,702.26
- **Total Units Sold:** 1,125,806
- **Profit Margin:** 14.23%
- **Highest Sales Segment:** Government
- **Highest Sales Country:** United States of America
- **Highest Sales Product:** Paseo

## Machine Learning Model

A Random Forest Regressor was implemented using Scikit-learn to predict sales.

### Model Evaluation

| Metric | Result |
|---|---:|
| MAE | 12,821.71 |
| RMSE | 26,397.93 |
| R² Score | 0.9877 |

The model was evaluated using a chronological train-test split. Further validation against baseline models and additional unseen data is recommended.

## Dashboards

### Microsoft Excel

Created an Excel dashboard containing four KPIs and six charts to analyze sales, profit, and units sold.

### Microsoft Power BI

Created an interactive dashboard containing four KPIs, five visualizations, and slicers for Year, Country, Segment, and Product.

## Business Recommendations

1. Focus on high-performing customer segments.
2. Identify successful products and optimize inventory planning.
3. Monitor country-wise sales performance.
4. Evaluate profitability before introducing discounts.
5. Use sales trends and predictive analytics to support business planning.

## Project Deliverables

- Python analysis script
- Cleaned sales dataset
- Excel dashboard
- Power BI dashboard
- Machine learning predictions
- Analysis visualizations
- Final project report

