"""Lõi tính toán NutriBudget AI: Data Processing (BMI/BMR/TDEE) + Optimization Engine (MILP)."""
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

GOAL_DELTA = {"lose": -400, "maintain": 0, "gain": 400}
GOAL_VI = {"lose": "giảm cân", "maintain": "giữ cân", "gain": "tăng cân"}


def _clean_foods(foods: pd.DataFrame) -> pd.DataFrame:
    df = foods.copy()
    num_cols = ["price", "kcal", "protein", "carb", "fat", "max_serving"]
    for col in num_cols:
        if col not in df.columns:
            raise ValueError(f"Thiếu cột '{col}' trong foods.csv")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["category"] = df.get("category", "").astype(str).str.strip().str.lower()
    df["name"] = df.get("name", "").astype(str).str.strip()
    df = df.dropna(subset=num_cols).reset_index(drop=True)
    df = df[df["max_serving"] > 0].reset_index(drop=True)

    if len(df) == 0:
        raise ValueError("Dataset foods.csv không có món hợp lệ.")
    return df


def calc_metrics(u):
    """Data Processing: BMI, BMR (Mifflin-St Jeor), TDEE và mục tiêu calo/đạm."""
    sex = str(u.get("sex", "male")).strip().lower()
    goal = str(u.get("goal", "maintain")).strip().lower()
    if goal not in GOAL_DELTA:
        goal = "maintain"

    age = float(u["age"])
    height_cm = float(u["height_cm"])
    weight_kg = float(u["weight_kg"])
    activity = float(u.get("activity", 1.375))

    bmi = weight_kg / ((height_cm / 100.0) ** 2)
    sex_const = 5.0 if sex == "male" else -161.0
    bmr = 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age + sex_const
    tdee = bmr * activity
    target = max(1200.0, tdee + GOAL_DELTA[goal])
    protein_min = 1.6 * weight_kg
    return bmi, bmr, tdee, target, protein_min


def _solve(foods: pd.DataFrame, target: float, protein_min: float, budget, min_items=6, min_breakfast=1, min_lunch_dinner=3):
    n = len(foods)
    maxs = np.maximum(1.0, np.floor(foods["max_serving"].to_numpy(float)))
    price = foods["price"].to_numpy(float)
    kcal = foods["kcal"].to_numpy(float)
    protein = foods["protein"].to_numpy(float)
    fat = foods["fat"].to_numpy(float)
    carb = foods["carb"].to_numpy(float)
    cat = foods["category"].to_numpy()

    def row(vals):  # hệ số cho x, 0 cho y
        return np.concatenate([vals, np.zeros(n)])

    A, lb, ub = [], [], []

    def add(a, lo, hi):
        A.append(a)
        lb.append(lo)
        ub.append(hi)

    add(row(kcal), 0.95 * target, 1.05 * target)
    add(row(protein), protein_min, np.inf)
    add(row(fat), 0.0, 0.35 * target / 9.0)
    add(row(carb), 0.40 * target / 4.0, 0.70 * target / 4.0)

    if budget is not None:
        add(row(price), 0.0, float(budget))

    for i in range(n):
        a1 = np.zeros(2 * n)
        a1[i] = 1.0
        a1[n + i] = -maxs[i]
        add(a1, -np.inf, 0.0)

        a2 = np.zeros(2 * n)
        a2[i] = 1.0
        a2[n + i] = -1.0
        add(a2, 0.0, np.inf)

    ysum = lambda mask: np.concatenate([np.zeros(n), mask.astype(float)])

    if min_items > 0 and n >= min_items:
        add(ysum(np.ones(n)), float(min_items), np.inf)

    breakfast_mask = cat == "sáng"
    if min_breakfast > 0 and np.sum(breakfast_mask) >= min_breakfast:
        add(ysum(breakfast_mask), float(min_breakfast), np.inf)

    lunch_dinner_mask = cat.isin(["trưa/tối", "trưa", "tối"]) if hasattr(cat, "isin") else np.isin(cat, ["trưa/tối", "trưa", "tối"])
    if min_lunch_dinner > 0 and np.sum(lunch_dinner_mask) >= min_lunch_dinner:
        add(ysum(lunch_dinner_mask), float(min_lunch_dinner), np.inf)

    c = np.concatenate([price, np.zeros(n)])
    integrality = np.ones(2 * n)
    bounds = Bounds(np.zeros(2 * n), np.concatenate([maxs, np.ones(n)]))

    return milp(
        c,
        constraints=LinearConstraint(np.array(A, dtype=float), np.array(lb, dtype=float), np.array(ub, dtype=float)),
        integrality=integrality,
        bounds=bounds,
    )


def optimize(u, foods: pd.DataFrame):
    df = _clean_foods(foods)
    bmi, bmr, tdee, target, protein_min = calc_metrics(u)
    metrics = {
        "bmi": round(bmi, 1),
        "bmr": round(bmr),
        "tdee": round(tdee),
        "target_kcal": round(target),
    }

    res = _solve(df, target, protein_min, u.get("budget"))
    if not res.success:
        res2 = _solve(df, target, protein_min, None)
        if res2.success and res2.x is not None:
            need = int(round(float(np.dot(df["price"], np.round(res2.x[: len(df)])))))
            msg = f"Ngân sách quá thấp. Với mục tiêu của bạn cần tối thiểu khoảng {need:,}đ mỗi ngày.".replace(",", ".")
        else:
            msg = "Không tìm được thực đơn thỏa mãn các điều kiện dinh dưỡng. Hãy thử đổi mục tiêu hoặc thêm món vào dữ liệu."
        return {"status": "infeasible", "message": msg, "metrics": metrics}

    x = np.round(res.x[: len(df)]).astype(int)
    menu = []
    for i, k in enumerate(x):
        if k > 0:
            r = df.iloc[i]
            menu.append({
                "name": r["name"],
                "category": r["category"],
                "servings": int(k),
                "cost": float(r["price"] * k),
                "kcal": float(r["kcal"] * k),
                "protein": float(r["protein"] * k),
                "carb": float(r["carb"] * k),
                "fat": float(r["fat"] * k),
            })

    totals = {k: sum(item[k] for item in menu) for k in ("kcal", "protein", "carb", "fat")}
    targets = {
        "kcal_min": 0.95 * target,
        "kcal_max": 1.05 * target,
        "protein_min": protein_min,
        "fat_max": 0.35 * target / 9.0,
        "carb_min": 0.40 * target / 4.0,
        "carb_max": 0.70 * target / 4.0,
    }
    return {
        "status": "ok",
        "metrics": metrics,
        "menu": menu,
        "totals": totals,
        "targets": targets,
        "total_cost": sum(item["cost"] for item in menu),
        "total_kcal": totals["kcal"],
    }