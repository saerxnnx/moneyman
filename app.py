import math
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")


def read_integer(prompt: str, minimum: int, maximum: int) -> int:
    while True:
        try:
            value = int(input(prompt).strip())
        except ValueError:
            print("정수로 입력해 주세요.")
            continue
        if minimum <= value <= maximum:
            return value
        print(f"{minimum}부터 {maximum} 사이의 값으로 입력해 주세요.")


def read_amount(prompt: str) -> float:
    while True:
        try:
            value = float(input(prompt).strip())
        except ValueError:
            print("금액을 숫자로 입력해 주세요.")
            continue
        if math.isfinite(value) and value >= 0:
            return value
        print("0 이상의 유효한 금액을 입력해 주세요.")


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"모델 파일을 찾을 수 없습니다: {MODEL_PATH}. 먼저 python3.12 train.py를 실행해 주세요."
        )

    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "feature_names_in_"):
        raise ValueError("모델에 입력 특성 정보가 없습니다. train.py로 모델을 다시 학습해 주세요.")
    model_features = list(model.feature_names_in_)

    print("이번 달 누적 지출 정보를 입력해 주세요. 금액 단위는 INR입니다.")
    while True:
        elapsed_days = read_integer("경과 일수: ", 1, 31)
        remaining_days = read_integer("남은 일수: ", 0, 30)
        if 28 <= elapsed_days + remaining_days <= 31:
            break
        print("경과 일수와 남은 일수의 합은 해당 월의 일수(28~31일)여야 합니다.")

    cumulative_food = read_amount("현재까지 식비: ")
    cumulative_transportation = read_amount("현재까지 교통비: ")
    cumulative_shopping = read_amount("현재까지 쇼핑비: ")
    cumulative_total_expense = read_amount(
        "현재까지 총지출(위 세 항목 외 지출 포함): "
    )
    monthly_budget = read_amount("이번 달 목표 예산: ")

    input_features = {
        "elapsed_days": elapsed_days,
        "remaining_days": remaining_days,
        "cumulative_food": cumulative_food,
        "cumulative_transportation": cumulative_transportation,
        "cumulative_shopping": cumulative_shopping,
        "cumulative_total_expense": cumulative_total_expense,
        "average_daily_expense": cumulative_total_expense / elapsed_days,
        "food_spending_ratio": (
            cumulative_food / cumulative_total_expense
            if cumulative_total_expense
            else 0
        ),
        "transportation_spending_ratio": (
            cumulative_transportation / cumulative_total_expense
            if cumulative_total_expense
            else 0
        ),
        "shopping_spending_ratio": (
            cumulative_shopping / cumulative_total_expense
            if cumulative_total_expense
            else 0
        ),
    }
    missing_features = set(model_features).difference(input_features)
    if missing_features:
        raise ValueError(
            "앱에서 계산하지 않는 모델 입력 특성이 있습니다: "
            f"{', '.join(sorted(missing_features))}. 모델과 train.py를 확인해 주세요."
        )

    features = pd.DataFrame(
        [[input_features[name] for name in model_features]],
        columns=model_features,
    )
    prediction = float(model.predict(features)[0])
    print(f"이번 달 예상 총지출: INR {prediction:,.2f}")

    month_days = elapsed_days + remaining_days
    category_totals = {
        "식비": cumulative_food,
        "교통비": cumulative_transportation,
        "쇼핑비": cumulative_shopping,
    }
    category_predictions = {
        category: amount / elapsed_days * month_days
        for category, amount in category_totals.items()
    }
    print("\n[기능 B] 소비 유형별 월말 예상 지출")
    for category, amount in category_predictions.items():
        print(f"{category}: INR {amount:,.2f}")

    highest_amount = max(category_predictions.values())
    highest_categories = [
        category
        for category, amount in category_predictions.items()
        if amount == highest_amount
    ]
    print(f"가장 지출이 큰 유형: {', '.join(highest_categories)}")

    remaining_budget = monthly_budget - cumulative_total_expense
    daily_recommended_spend = (
        max(remaining_budget, 0) / remaining_days if remaining_days > 0 else 0
    )
    print("\n[기능 C] 목표 예산 분석")
    print(f"예산 잔액: INR {remaining_budget:,.2f}")
    if remaining_days > 0:
        print(f"남은 날짜 동안 하루 권장 소비액: INR {daily_recommended_spend:,.2f}")
    else:
        print("남은 날짜가 없어 하루 권장 소비액은 INR 0.00입니다.")

    if cumulative_total_expense > monthly_budget:
        print("예산 초과 위험: 현재까지의 지출이 이미 목표 예산을 초과했습니다.")
    elif prediction > monthly_budget:
        print(
            "예산 초과 위험: 월말 예상 총지출 "
            f"INR {prediction:,.2f}이 목표 예산 INR {monthly_budget:,.2f}을 초과합니다."
        )
    else:
        print(
            "예산 초과 위험 낮음: 월말 예상 총지출이 "
            f"목표 예산 INR {monthly_budget:,.2f} 이내입니다."
        )


if __name__ == "__main__":
    main()
