import json
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types
import llm
from optimizer import optimize
from ai_features import extract_profile, build_reply, explain

load_dotenv(Path(__file__).parent / ".env", override=True)

app = FastAPI(title="NutriBudget AI Service")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
foods = pd.read_csv(Path(__file__).parent / "foods.csv")  # Dataset: món ăn, dinh dưỡng, giá tiền


class ChatIn(BaseModel):
    message: str
    profile: dict = {}


class UserInput(BaseModel):
    sex: str
    age: int
    height_cm: float
    weight_kg: float
    goal: str
    budget: float
    activity: float = 1.375


class AIMenuIn(BaseModel):
    sex: str
    age: int
    height_cm: float
    weight_kg: float
    goal: str
    budget: float
    activity: float = 1.375
    note: str = ""


class ExplainIn(BaseModel):
    profile: dict
    result: dict


@app.get("/health")
def health():
    return {"ok": True, "foods": len(foods), "ai_provider": llm.provider(), "ai_model": llm.model_name()}


@app.post("/chat")        # Bước 1: Chatbot tiếp nhận yêu cầu và trích xuất thông tin
def chat(c: ChatIn):
    profile, mode, err = extract_profile(c.message, c.profile)
    missing, reply = build_reply(profile)
    return {"profile": profile, "missing": missing, "reply": reply, "mode": mode, "ai_error": err}


@app.post("/optimize")    # Bước 2-3: Data Processing (BMI, BMR, TDEE) + Optimization Engine (MILP)
@app.post("/api/menu")
def run(u: UserInput):
    try:
        return optimize(u.model_dump(), foods)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi tối ưu thực đơn: {e}")


@app.post("/api/ai-menu")
def ai_menu(u: AIMenuIn):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="Thiếu GEMINI_API_KEY trong ml-service/.env")

    goal_vn = {"lose": "giảm cân", "maintain": "giữ cân", "gain": "tăng cân"}.get(u.goal, u.goal)
    prompt = f"""
    Bạn là chuyên gia dinh dưỡng Việt Nam. Hãy lập hóa đơn thực đơn 1 ngày phù hợp với:
- Giới tính: {u.sex}, Tuổi: {u.age}, Cao: {u.height_cm} cm, Nặng: {u.weight_kg} kg
- Mức vận động: {u.activity}, Mục tiêu: {goal_vn}
- Ngân sách tối đa: {int(u.budget):,} VNĐ
- Ghi chú: {u.note or "Không có"}

    Trả về ĐÚNG JSON (không markdown) theo mẫu:
    {{
      "status": "ok",
      "metrics": {{
        "bmi": 22.5,
        "bmr": 1600,
        "tdee": 2400,
        "target_kcal": 2400
      }},
      "menu": [
        {{
          "name": "Tên món (đơn vị)",
          "category": "sáng",
          "servings": 1,
          "kcal": 300,
          "cost": 25000,
          "protein": 15,
          "carb": 35,
          "fat": 5
        }}
      ],
      "total_kcal": 2100,
      "total_cost": 85000,
      "advice": "Giải thích ngắn gọn"
    }}
    """

    try:
        client = genai.Client(api_key=api_key)
        model_name = "gemini-3.5-flash-lite"
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.4,
            ),
        )
        data = json.loads(resp.text)
        if not isinstance(data, dict):
            raise ValueError("Phản hồi từ Gemini không phải JSON object hợp lệ")
        data.setdefault("status", "ok")
        data.setdefault("menu", [])
        data.setdefault("total_kcal", sum(float(x.get("kcal", 0) or 0) for x in data["menu"]))
        data.setdefault("total_cost", sum(float(x.get("cost", 0) or 0) for x in data["menu"]))
        data.setdefault("advice", "")
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi gọi Gemini AI: {e}")


@app.post("/explain")     # Bước 4: AI phân tích và giải thích kết quả
def explain_api(e: ExplainIn):
    text, source, err = explain(e.profile, e.result)
    return {"text": text, "source": source, "model": llm.model_name() if source == "ai" else None, "ai_error": err}