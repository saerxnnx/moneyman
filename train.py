import calendar
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


DATA_PATH = Path(__file__).resolve().with_name("spending_data.csv")
MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")
FEATURE_COLUMNS = [
    "elapsed_days",
    "remaining_days",
    "cumulative_food",
    "cumulative_transportation",
    "cumulative_shopping",
    "cumulative_total_expense",
    "average_daily_expense",
    "food_spending_ratio",
    "transportation_spending_ratio",
    "shopping_spending_ratio",
]
TARGET_COLUMN = "monthly_total_expense"
MINIMUM_R2 = 0.8


def build_training_data(
    data_path: Path,
) -> tuple[pd.DataFrame, pd.Series, list[pd.Period]]:
    data = pd.read_csv(data_path, encoding="utf-8-sig")
    required_columns = {"Date", "Category", "Amount", "Income/Expense"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"CSV에 필요한 열이 없습니다: {', '.join(sorted(missing_columns))}")

    data["Date"] = pd.to_datetime(
        data["Date"], format="mixed", dayfirst=True, errors="coerce"
    )
    data["Amount"] = pd.to_numeric(data["Amount"], errors="coerce")
    if data["Date"].isna().any():
        raise ValueError("날짜를 해석할 수 없는 CSV 행이 있습니다.")
    if data["Amount"].isna().any():
        raise ValueError("지출 금액이 숫자가 아닌 CSV 행이 있습니다.")

    expenses = data.loc[
        data["Income/Expense"].astype(str).str.strip().str.casefold().eq("expense")
    ].copy()
    if expenses.empty:
        raise ValueError("Expense 행이 없어 학습 데이터를 만들 수 없습니다.")

    expenses["Category"] = expenses["Category"].fillna("").astype(str).str.strip()
    expenses["Month"] = expenses["Date"].dt.to_period("M")
    expenses["Day"] = expenses["Date"].dt.day
    latest_month = expenses["Month"].max()
    complete_months = sorted(month for month in expenses["Month"].unique() if month < latest_month)
    if len(complete_months) < 2:
        raise ValueError("평가를 위해 최소 2개의 완료된 지출 월이 필요합니다.")

    samples = []
    targets = []
    sample_months = []
    for month in complete_months:
        monthly_expenses = expenses.loc[expenses["Month"].eq(month)]
        days_in_month = calendar.monthrange(month.year, month.month)[1]
        daily_total = monthly_expenses.groupby("Day")["Amount"].sum()
        daily_by_category = monthly_expenses.pivot_table(
            index="Day",
            columns="Category",
            values="Amount",
            aggfunc="sum",
            fill_value=0,
        )
        all_days = range(1, days_in_month + 1)
        daily_total = daily_total.reindex(all_days, fill_value=0)
        category_totals = daily_by_category.reindex(all_days, fill_value=0)
        cumulative_total = daily_total.cumsum()

        category_columns = {
            "cumulative_food": "Food",
            "cumulative_transportation": "Transportation",
            "cumulative_shopping": "Shopping",
        }
        cumulative_categories = {
            feature: (
                category_totals[category].cumsum()
                if category in category_totals.columns
                else pd.Series(0, index=all_days, dtype=float)
            )
            for feature, category in category_columns.items()
        }
        monthly_target = monthly_expenses["Amount"].sum()

        for day in all_days:
            food = cumulative_categories["cumulative_food"].loc[day]
            transportation = cumulative_categories["cumulative_transportation"].loc[day]
            shopping = cumulative_categories["cumulative_shopping"].loc[day]
            total = cumulative_total.loc[day]
            samples.append(
                {
                    "elapsed_days": day,
                    "remaining_days": days_in_month - day,
                    "cumulative_food": food,
                    "cumulative_transportation": transportation,
                    "cumulative_shopping": shopping,
                    "cumulative_total_expense": total,
                    "average_daily_expense": total / day,
                    "food_spending_ratio": food / total if total else 0,
                    "transportation_spending_ratio": transportation / total if total else 0,
                    "shopping_spending_ratio": shopping / total if total else 0,
                }
            )
            targets.append(monthly_target)
            sample_months.append(month)

    features = pd.DataFrame(samples, columns=FEATURE_COLUMNS)
    target = pd.Series(targets, name=TARGET_COLUMN)
    return features, target, sample_months


def main() -> None:
    features, target, sample_months = build_training_data(DATA_PATH)
    monthly_targets = (
        pd.DataFrame({"month": sample_months, TARGET_COLUMN: target})
        .drop_duplicates("month")
        .set_index("month")[TARGET_COLUMN]
    )
    first_quartile = monthly_targets.quantile(0.25)
    third_quartile = monthly_targets.quantile(0.75)
    interquartile_range = third_quartile - first_quartile
    lower_bound = first_quartile - 1.5 * interquartile_range
    upper_bound = third_quartile + 1.5 * interquartile_range
    inlier_months = monthly_targets[
        monthly_targets.between(lower_bound, upper_bound)
    ].index
    inlier_mask = pd.Series(sample_months).isin(inlier_months).to_numpy()
    features = features.loc[inlier_mask].reset_index(drop=True)
    target = target.loc[inlier_mask].reset_index(drop=True)
    sample_months = [month for month in sample_months if month in inlier_months]
    print(
        f"IQR 이상치 제거: {monthly_targets.size - len(inlier_months)}개월 제외 "
        f"(월 지출 범위 {lower_bound:.2f}~{upper_bound:.2f})"
    )

    x_train, x_test, y_train, y_test, train_months, test_months = train_test_split(
        features,
        target,
        sample_months,
        test_size=0.2,
        random_state=42,
    )
    overlapping_months = set(train_months).intersection(test_months)
    if overlapping_months:
        print(
            "주의: 일별 행을 무작위 분할해 같은 달이 train/test 양쪽에 포함됩니다. "
            "R2는 새 달에 대한 일반화 성능보다 높게 나올 수 있습니다."
        )

    models = {
        "선형회귀": LinearRegression(),
        "랜덤포레스트": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),
    }
    results = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        print(f"{name}: R2={r2:.4f}, MAE={mae:.2f}")
        results.append((r2, mae, name, model))

    best_r2, best_mae, best_name, best_model = max(
        results, key=lambda result: (result[0], -result[1])
    )
    if best_r2 >= MINIMUM_R2:
        joblib.dump(best_model, MODEL_PATH)
        print(f"저장 완료: {MODEL_PATH} ({best_name}, R2={best_r2:.4f}, MAE={best_mae:.2f})")
    else:
        print(
            f"모델을 저장하지 않았습니다: 최고 R2={best_r2:.4f} "
            f"(< {MINIMUM_R2:.1f}). 데이터와 특징을 확인해 주세요."
        )


if __name__ == "__main__":
    main()