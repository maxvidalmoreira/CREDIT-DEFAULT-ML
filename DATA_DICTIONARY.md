# Data Dictionary — credit_scoring_mx_synthetic.csv

Target: `default` (1 = incumplió / no pagó, 0 = pagó)

`prob_default_true_synth` es **solo para análisis** (fue usado para generar el target). Para entrenar modelos, puedes eliminarlo.

| Column | Type | Description |
|---|---|---|
| applicant_id | string | Identificador único del solicitante |
| application_date | date | Fecha de solicitud (YYYY-MM-DD) |
| age | int | Edad |
| income_monthly_mxn | int | Ingreso mensual (MXN) |
| employment_years | float | Antigüedad laboral (años) |
| marital_status | category | Estado civil |
| education_level | category | Nivel educativo |
| residence_status | category | Estatus de vivienda |
| region | category | Estado/Región (MX) |
| has_bank_account | int(0/1) | Cuenta bancaria declarada |
| phone_verified | int(0/1) | Teléfono verificado |
| email_verified | int(0/1) | Email verificado |
| credit_history_months | int | Historial crediticio (meses) |
| num_prev_loans | int | Número de créditos previos |
| num_prev_defaults | int | Número de incumplimientos previos |
| credit_utilization | float | Utilización de crédito (0–1) |
| inquiries_6m | int | Consultas de buró últimos 6 meses |
| delinquency_12m | int | Moras en últimos 12 meses |
| savings_balance_mxn | int | Saldo de ahorro (MXN) |
| checking_balance_mxn | int | Saldo cuenta corriente (MXN) |
| loan_amount_mxn | int | Monto del crédito (MXN) |
| term_months | int | Plazo (meses) |
| interest_rate_annual_pct | float | Tasa anual (%) |
| purpose | category | Propósito del crédito |
| dti | float | Debt-to-income (aprox) |
| on_time_payment_rate_prev | float | Tasa histórica de pagos a tiempo (0–1) |
| default | int(0/1) | Variable objetivo |
| prob_default_true_synth | float | Probabilidad 'real' usada para simular (remover en training) |
