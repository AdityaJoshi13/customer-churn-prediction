-- Feature engineering for the IBM Telco churn data.
-- Every feature here is computed from one customer's own row, so it is safe to run
-- on the whole table before the train/test split (no information leaks between rows).

DROP TABLE IF EXISTS customer_features;

CREATE TABLE customer_features AS
WITH cleaned AS (
    SELECT
        customerID,
        gender,
        SeniorCitizen,
        Partner,
        Dependents,
        tenure,
        PhoneService,
        MultipleLines,
        InternetService,
        OnlineSecurity,
        OnlineBackup,
        DeviceProtection,
        TechSupport,
        StreamingTV,
        StreamingMovies,
        Contract,
        PaperlessBilling,
        PaymentMethod,
        MonthlyCharges,
        -- 11 brand-new customers (tenure 0) have a blank TotalCharges: they have not been billed yet.
        CASE WHEN TRIM(TotalCharges) = '' THEN 0.0 ELSE CAST(TotalCharges AS REAL) END AS TotalCharges,
        CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END AS churn
    FROM customers_raw
)
SELECT
    *,
    -- Lifecycle stage
    CASE
        WHEN tenure <= 6  THEN '0-6m'
        WHEN tenure <= 12 THEN '7-12m'
        WHEN tenure <= 24 THEN '13-24m'
        WHEN tenure <= 48 THEN '25-48m'
        ELSE '49m+'
    END AS tenure_bucket,

    -- How many optional services the customer pays for (stickiness)
    (CASE WHEN OnlineSecurity   = 'Yes' THEN 1 ELSE 0 END +
     CASE WHEN OnlineBackup     = 'Yes' THEN 1 ELSE 0 END +
     CASE WHEN DeviceProtection = 'Yes' THEN 1 ELSE 0 END +
     CASE WHEN TechSupport      = 'Yes' THEN 1 ELSE 0 END +
     CASE WHEN StreamingTV      = 'Yes' THEN 1 ELSE 0 END +
     CASE WHEN StreamingMovies  = 'Yes' THEN 1 ELSE 0 END +
     CASE WHEN MultipleLines    = 'Yes' THEN 1 ELSE 0 END) AS num_addon_services,

    -- Protection-type services (security + support) that tend to reduce churn
    (CASE WHEN OnlineSecurity = 'Yes' THEN 1 ELSE 0 END +
     CASE WHEN TechSupport    = 'Yes' THEN 1 ELSE 0 END) AS num_protection_services,

    -- Average bill over the customer's life vs. today's bill: a positive gap means the
    -- customer now pays more than they used to (a price increase or an upgrade).
    CASE WHEN tenure > 0 THEN TotalCharges / tenure ELSE MonthlyCharges END AS avg_monthly_spend,
    MonthlyCharges - CASE WHEN tenure > 0 THEN TotalCharges / tenure ELSE MonthlyCharges END AS charge_increase,

    CASE WHEN PaymentMethod LIKE '%automatic%' THEN 1 ELSE 0 END AS is_auto_pay,
    CASE WHEN Contract = 'Month-to-month' THEN 1 ELSE 0 END AS is_month_to_month,
    CASE WHEN Partner = 'Yes' OR Dependents = 'Yes' THEN 1 ELSE 0 END AS has_family
FROM cleaned;
