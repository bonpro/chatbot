"""Chatbot trích xuất thông tin + giải thích kết quả bằng AI. Có phương án dự phòng khi chưa có khóa API."""
import json, re
import llm

REQUIRED = ["sex", "age", "height_cm", "weight_kg", "goal", "budget"]
LABEL = {"sex": "giới tính", "age": "tuổi", "height_cm": "chiều cao", "weight_kg": "cân nặng",
         "goal": "mục tiêu (giảm, giữ hay tăng cân)", "budget": "ngân sách mỗi ngày"}
ACTIVITIES = [1.2, 1.375, 1.55, 1.725, 1.9]
GOAL_VI = {"lose": "giảm cân", "maintain": "giữ cân", "gain": "tăng cân"}


# ---------- Trích xuất thông tin ----------
def _num(s):
    s = s.strip()
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", s): return float(s.replace(".", ""))
    if re.fullmatch(r"\d{1,3}(,\d{3})+", s): return float(s.replace(",", ""))
    return float(s.replace(",", "."))


def rule_extract(text: str) -> dict:
    """Phương án dự phòng: nhận dạng bằng biểu thức chính quy (không cần AI)."""
    t = text.lower().replace("việt nam", " ")
    out = {}
    if re.search(r"(?<!\w)(nữ|nu)(?!\w)", t): out["sex"] = "female"
    elif re.search(r"(?<!\w)nam(?!\w)", t): out["sex"] = "male"
    m = re.search(r"(\d{1,2})\s*(?:tuổi|t)(?!\w)", t) or re.search(r"tuổi\s*(\d{1,2})", t)
    if m: out["age"] = int(m.group(1))
    m = re.search(r"(?<!\d)([12])\s*m\s*(\d{2})(?!\d)", t)
    if m: out["height_cm"] = int(m.group(1)) * 100 + int(m.group(2))
    else:
        m = re.search(r"(?<!\d)([12][.,]\d{1,2})\s*m(?!\w)", t)
        if m: out["height_cm"] = round(_num(m.group(1)) * 100)
        else:
            m = re.search(r"(\d{3})\s*cm", t) or re.search(r"cao\s*(\d{3})", t)
            if m: out["height_cm"] = int(m.group(1))
    m = re.search(r"(\d{2,3}(?:[.,]\d)?)\s*(?:kg|kí|ký|kilo)", t) or re.search(r"nặng\s*(\d{2,3}(?:[.,]\d)?)", t)
    if m: out["weight_kg"] = _num(m.group(1))
    if re.search(r"giảm|ốm đi|gầy đi", t): out["goal"] = "lose"
    elif re.search(r"tăng", t): out["goal"] = "gain"
    elif re.search(r"giữ|duy trì", t): out["goal"] = "maintain"
    m = re.search(r"(\d+(?:[.,]\d+)*)\s*(k|nghìn|ngàn|triệu|tr|đ|vnđ|vnd|đồng)(?!\w)", t)
    if m:
        mult = {"k": 1e3, "nghìn": 1e3, "ngàn": 1e3, "triệu": 1e6, "tr": 1e6}.get(m.group(2), 1)
        out["budget"] = _num(m.group(1)) * mult
    else:
        m = re.search(r"(ngân sách|budget)\D{0,15}(\d[\d.,]*)", t)
        if m:
            v = _num(m.group(2).rstrip(".,"))
            out["budget"] = v * 1000 if v < 1000 else v
    if re.search(r"ít vận động|ngồi nhiều|văn phòng|không tập", t): out["activity"] = 1.2
    elif re.search(r"lao động nặng|vận động viên", t): out["activity"] = 1.9
    else:
        m = re.search(r"(\d)\s*buổi", t)
        if m:
            n = int(m.group(1)); out["activity"] = 1.375 if n <= 3 else (1.55 if n <= 5 else 1.725)
    return out


def _clean(d: dict) -> dict:
    """Kiểm tra giá trị hợp lệ, bỏ giá trị vô lý."""
    o = {}
    try:
        if d.get("sex") in ("male", "female"): o["sex"] = d["sex"]
        if d.get("goal") in GOAL_VI: o["goal"] = d["goal"]
        if d.get("age") is not None and 5 <= float(d["age"]) <= 100: o["age"] = int(float(d["age"]))
        if d.get("height_cm") is not None and 100 <= float(d["height_cm"]) <= 220: o["height_cm"] = float(d["height_cm"])
        if d.get("weight_kg") is not None and 20 <= float(d["weight_kg"]) <= 250: o["weight_kg"] = float(d["weight_kg"])
        if d.get("budget") is not None and 10000 <= float(d["budget"]) <= 5_000_000: o["budget"] = float(d["budget"])
        if d.get("activity") is not None and float(d["activity"]) in ACTIVITIES: o["activity"] = float(d["activity"])
    except (TypeError, ValueError):
        pass
    return o


EXTRACT_SYSTEM = (
    "Bạn là bộ trích xuất thông tin cho ứng dụng thực đơn dinh dưỡng. Đọc tin nhắn tiếng Việt của người dùng "
    "và trả về DUY NHẤT một đối tượng JSON, chỉ gồm những khóa người dùng thực sự đã nói tới: "
    'sex ("male" hoặc "female"), age (số nguyên), height_cm (số), weight_kg (số), '
    "activity (một trong 1.2, 1.375, 1.55, 1.725, 1.9: ít vận động, tập nhẹ, vừa, nhiều, rất nhiều), "
    'goal ("lose", "maintain" hoặc "gain"), budget (số, VNĐ mỗi ngày, ví dụ 80k là 80000). '
    "Không đoán giá trị chưa được nói. Không viết thêm chữ nào ngoài JSON."
)


def extract_profile(message: str, profile: dict):
    """Trả về (profile mới, chế độ 'ai' hoặc 'rule', ghi chú lỗi)."""
    found, mode, err = {}, "rule", None
    if llm.provider():
        try:
            raw = llm.ask_llm(EXTRACT_SYSTEM, f"Thông tin đã có: {json.dumps(profile, ensure_ascii=False)}\nTin nhắn mới: {message}", 400)
            m = re.search(r"\{.*\}", raw, re.S)
            found = _clean(json.loads(m.group(0))) if m else {}
            mode = "ai"
        except Exception as e:  # lỗi mạng, sai khóa, sai tên model...
            err = f"{type(e).__name__}: {e}"
    for k, v in _clean(rule_extract(message)).items():
        found.setdefault(k, v)  # bổ sung phần AI bỏ sót
    return {**profile, **found}, mode, err


def build_reply(profile: dict):
    missing = [k for k in REQUIRED if k not in profile]
    if missing:
        ask = ", ".join(LABEL[k] for k in missing)
        if len(profile) == 0:
            return missing, ("Chào bạn, mình là trợ lý NutriBudget. Hãy cho mình biết giới tính, tuổi, chiều cao, cân nặng, "
                             "mục tiêu (giảm, giữ hay tăng cân) và ngân sách mỗi ngày. Bạn có thể viết cả vào một câu.")
        return missing, f"Mình ghi nhận rồi. Bạn cho mình biết thêm: {ask}."
    return missing, "Đủ thông tin rồi, mình đang tính thực đơn rẻ nhất cho bạn."


# ---------- Giải thích kết quả bằng AI ----------
def bmi_label(b):
    return "thiếu cân" if b < 18.5 else "bình thường" if b < 23 else "thừa cân" if b < 25 else "béo phì"


EXPLAIN_SYSTEM = (
    "Bạn là chuyên gia dinh dưỡng giải thích kết quả của hệ thống tối ưu thực đơn NutriBudget AI. "
    "Viết bằng tiếng Việt, văn bản thuần (không dùng markdown, không gạch đầu dòng, không ký hiệu in đậm), "
    "khoảng 180 đến 230 từ, gồm 3 đoạn ngắn: (1) nhận xét thể trạng và nhu cầu năng lượng của người dùng; "
    "(2) vì sao thực đơn này được chọn và nó đáp ứng mục tiêu, ngân sách ra sao; "
    "(3) một vài lưu ý hoặc gợi ý cải thiện thực tế. Chỉ dùng số liệu trong dữ liệu được cung cấp, "
    "không tự bịa con số mới, không chẩn đoán bệnh. Cuối cùng nhắc ngắn đây là gợi ý tham khảo."
)


def vn(n):
    return f"{round(n):,}".replace(",", ".")


def template_explain(profile, result):
    m, t = result["metrics"], result["totals"]
    return (f"Chỉ số BMI của bạn là {m['bmi']} ({bmi_label(m['bmi'])}). Nhu cầu năng lượng mỗi ngày (TDEE) khoảng {m['tdee']} kcal, "
            f"với mục tiêu {GOAL_VI[profile['goal']]} bạn nên ăn khoảng {m['target_kcal']} kcal.\n\n"
            f"Thực đơn gồm {len(result['menu'])} món, tổng {round(t['kcal'])} kcal, {round(t['protein'])}g đạm, "
            f"chi phí {vn(result['total_cost'])}đ trong ngân sách {vn(profile['budget'])}đ. "
            "Đây là cách chọn món có tổng chi phí thấp nhất trong các phương án đạt đủ yêu cầu dinh dưỡng.\n\n"
            "(Bản giải thích mặc định. Hãy cấu hình khóa API trong ml-service/.env để AI viết giải thích chi tiết hơn.)")


def explain(profile, result):
    """Trả về (văn bản, nguồn, lỗi)."""
    if not llm.provider():
        return template_explain(profile, result), "template", None
    data = {
        "nguoi_dung": {**profile, "muc_tieu": GOAL_VI[profile["goal"]]},
        "chi_so": {**result["metrics"], "bmi_phan_loai": bmi_label(result["metrics"]["bmi"])},
        "muc_tieu_dinh_duong": result["targets"],
        "thuc_te": result["totals"],
        "tong_chi_phi": result["total_cost"],
        "thuc_don": [{"mon": x["name"], "bua": x["category"], "so_khau_phan": x["servings"], "tien": x["cost"], "kcal": x["kcal"]} for x in result["menu"]],
    }
    try:
        text = llm.ask_llm(EXPLAIN_SYSTEM, json.dumps(data, ensure_ascii=False), 700)
        return text, "ai", None
    except Exception as e:
        return template_explain(profile, result), "template", f"{type(e).__name__}: {e}"