# Phase 7 — System Development

## 1. Objective

The objective of Phase 7 was to turn the selected **Logistic Regression** pipeline from Phases 5–6 into a functional, interactive web prototype where users can enter customer attributes, submit a prediction request, and view both the predicted churn class and estimated churn probability.

The prototype intentionally stays lightweight (no authentication, databases, or dashboards) so the focus remains on reliability, clarity, and faithful integration with the evaluated Scikit-learn pipeline.

---

## 2. Technology Selection

| Technology | Version | Purpose |
|---|---|---|
| Python | `3.15.3` | Core programming language |
| Streamlit | `1.69.0` | Interactive web interface |
| Scikit-learn | `1.10.0` | Trained preprocessing + Logistic Regression pipeline |
| Pandas | `3.1.2` | Single-row input DataFrame preparation |
| NumPy | `2.5.5` | Numerical backend |
| Joblib | `1.6.0` | Loading the serialized model pipeline |

---

## 3. Application Architecture

The application separates machine learning logic from the user interface:

```text
app/app.py                         ← Streamlit UI (inputs, presets, warnings, results)
   │
   ▼
src/prediction.py                  ← Model loading, validation, DataFrame builder, inference
   │
   ├── imports constants & PROJECT_ROOT from src/preprocessing.py
   └── loads models/logistic_regression_pipeline.joblib (7,546 bytes)
```

### Key Files

- **[src/preprocessing.py](../src/preprocessing.py):** Defines `PROJECT_ROOT`, `NUMERICAL_FEATURES`, `CATEGORICAL_FEATURES`, cleaning, splitting, and the `ColumnTransformer`.
- **[src/prediction.py](../src/prediction.py):** Provides:
  - `load_model(model_path)` — loads the saved pipeline with clear `FileNotFoundError` / `RuntimeError` messages.
  - `get_valid_categories(model)` — reads allowed category values directly from the fitted `OneHotEncoder`.
  - `validate_customer_input(data, valid_categories)` — enforces hard validation rules and returns soft coherence warnings.
  - `build_input_dataframe(data)` — builds a single-row DataFrame ordered as `NUMERICAL_FEATURES + CATEGORICAL_FEATURES`.
  - `predict_churn(data, model=None, threshold=DEFAULT_THRESHOLD)` — computes probabilities using `predict_proba()` and classifies using the configurable `threshold` parameter (default `0.50`, not hardcoded inside the prediction logic).
  - `SAMPLE_PROFILES` — realistic **High-Risk Example** and **Low-Risk Example** presets for live demonstrations.
- **[app/app.py](../app/app.py):** Streamlit interface loading the model once via `@st.cache_resource`, organizing all 19 input features into 4 live sections, and displaying predictions only after the user clicks **Predict Customer Churn**.

---

## 4. Input Schema & Dependent-Field Logic

The application collects all **19** raw input features expected by the saved pipeline (`customerID` is excluded because it was dropped during training).

### Numerical Features (4)

| Feature | UI Control | Expected Type | Notes |
|---|---|---|---|
| `SeniorCitizen` | Selectbox (`No` / `Yes`) | `int64` (`0` / `1`) | Mapped to `0`/`1` before inference |
| `tenure` | Number input (`0`–`120`) | `int64` | Whole months only |
| `MonthlyCharges` | Number input (`$0`–`$500`) | `float64` | Non-negative |
| `TotalCharges` | Number input (`$0`–`$50,000`) | `float64` | Optional auto-calculate (`tenure × MonthlyCharges`) |

### Categorical Features (15, verified from `OneHotEncoder.categories_`)

| Section | Feature | Allowed Values |
|---|---|---|
| Demographic | `gender` | `Female`, `Male` |
| Demographic | `Partner` | `No`, `Yes` |
| Demographic | `Dependents` | `No`, `Yes` |
| Account | `Contract` | `Month-to-month`, `One year`, `Two year` |
| Account | `PaperlessBilling` | `No`, `Yes` |
| Account | `PaymentMethod` | `Bank transfer (automatic)`, `Credit card (automatic)`, `Electronic check`, `Mailed check` |
| Services | `PhoneService` | `No`, `Yes` |
| Services | `MultipleLines` | `No`, `No phone service`, `Yes` |
| Services | `InternetService` | `DSL`, `Fiber optic`, `No` |
| Services | `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | `No`, `No internet service`, `Yes` |

### Automatic Dependent-Field Locking

Because the widgets are rendered live (not inside `st.form`), invalid service combinations are prevented immediately:

- When `PhoneService == "No"`, `MultipleLines` is locked to `"No phone service"`.
- When `InternetService == "No"`, all six internet add-ons are locked to `"No internet service"`.
- When `PhoneService == "Yes"` or `InternetService` is `"DSL"` / `"Fiber optic"`, only `"No"` and `"Yes"` are offered, and Streamlit session state is sanitized to prevent option errors.

---

## 5. Configurable Decision Threshold

The application does **not** hardcode the classification threshold:

- `predict_churn()` accepts any `threshold` strictly between `0.0` and `1.0` (`DEFAULT_THRESHOLD = 0.50`).
- In the sidebar's collapsible **Advanced Settings**, users can adjust the **Decision Threshold** slider between `0.10` and `0.90` (default **`0.50`**, matching Phase 6 evaluation).
- A helper caption explains the trade-off: lowering the threshold catches more potential churners (higher recall) at the expense of more false positives (lower precision).

---

## 6. Testing and Verification

### 6.1 Prediction & Direct-Pipeline Parity Tests (`src/prediction.py`)

| Test Profile | Prediction | Churn Probability | Direct Pipeline Match |
|---|---|---:|---|
| High-Risk Example (preset) | `Churn` | `0.8296` | Exact match |
| Low-Risk Example (preset) | `No Churn` | `0.0066` | Exact match |
| Short tenure (`0` mo, `TotalCharges = 0`) | `Churn` | `0.8410` | Exact match |
| Long tenure (`72` mo, Two year) | `No Churn` | `0.1557` | Exact match |
| No phone + No internet | `No Churn` | `0.2773` | Exact match |
| DSL + mixed add-ons | `No Churn` | `0.1409` | Exact match |

### 6.2 Validation, Threshold & Error-Handling Tests

| Test Case | Result |
|---|---|
| High-Risk threshold `0.20` / `0.50` / `0.85` | `Churn` / `Churn` / `No Churn` (PASS) |
| Invalid thresholds (`0.0`, `1.0`, `-0.1`, `1.5`) | Rejected with `ValueError` (PASS) |
| Missing required feature (`Contract`) | Rejected with `ValueError` (PASS) |
| Invalid category (`'Five year'`) | Rejected with `ValueError` (PASS) |
| Negative `MonthlyCharges` / negative or fractional `tenure` | Rejected with `ValueError` (PASS) |
| Missing model file path | Clear `FileNotFoundError` (PASS) |
| Soft warning: `tenure = 0` & `TotalCharges > 0` | Warning emitted (PASS) |
| Soft warning: `tenure >= 2` & `TotalCharges < MonthlyCharges` | Warning emitted (PASS) |
| Soft warning: `PhoneService = "No"` & `MultipleLines = "Yes"` | Warning emitted (PASS) |
| Soft warning: `InternetService = "No"` & `TechSupport = "Yes"` | Warning emitted (PASS) |

### 6.3 Streamlit UI Interaction Tests (`streamlit.testing.v1.AppTest`)

| UI Check | Observed Behavior | Status |
|---|---|---|
| Initial render | Clean load, zero exceptions, no premature prediction | PASS |
| Load High-Risk Example → Predict | `83.0%` churn, `Churn` alert banner | PASS |
| Slider set to `0.90` → Predict | Flips High-Risk (`83.0%`) to `No Churn` | PASS |
| Load Low-Risk Example (`t=0.50`) → Predict | `0.7%` churn, `No Churn` banner | PASS |
| Reset to Defaults → Predict | `59.9%` churn (matches direct pipeline test) | PASS |
| Toggle `Phone Service` (`No` ↔ `Yes`) | Locks/unlocks `Multiple Lines` cleanly | PASS |
| Toggle `Internet Service` (`No` ↔ `DSL`) | Locks/unlocks all 6 add-ons cleanly | PASS |
| Auto-calculate `Total Charges` (`20 × $75.50`) | Computes `$1510.00` and disables manual input | PASS |

---

## 7. How to Run & Demonstrate

From the project root:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app/app.py
```

Suggested short demonstration flow:

1. Show the initial clean form and briefly point out the four sections covering all 19 customer features.
2. Click **Load High-Risk Example** → **Predict Customer Churn** (`83.0%`, `Churn`).
3. Open **Advanced Settings** and raise the threshold to `0.90` → click Predict again to show how the decision threshold affects classification.
4. Reset the threshold to `0.50`, click **Load Low-Risk Example** → Predict (`0.7%`, `No Churn`).
5. Switch **Internet Service** to `No` to show automatic dependent-field locking.

---

## 8. Screenshots (To Be Added)

Place captured screenshots in `reports/figures/` before submitting the final report:

- **Figure 1:** Initial app interface — `<!-- Insert screenshot: reports/figures/app_initial.png -->`
- **Figure 2:** High-risk prediction output — `<!-- Insert screenshot: reports/figures/app_high_risk.png -->`
- **Figure 3:** Low-risk prediction output — `<!-- Insert screenshot: reports/figures/app_low_risk.png -->`
- **Figure 4:** Dependent service locking (`InternetService = No`) — `<!-- Insert screenshot: reports/figures/app_locked_services.png -->`

---

## 9. Limitations & Future Improvements

- **Dataset scope:** The model is trained on the fictional IBM/Kaggle Telco Customer Churn dataset and must be retrained/validated on real local data before production use.
- **No persistence or CRM integration:** The app provides single-customer interactive scoring only (no batch CSV upload, database storage, or automated retention actions).
- **Probability calibration & decision support:** Predictions are estimates to assist human retention teams, not guarantees of future customer behavior.

---

**Phase 7 Status: Implementation & Testing Complete** *(screenshots to be captured during your local demo)*
