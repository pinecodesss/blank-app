from __future__ import annotations

import io
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Rectangle, Circle
import pandas as pd
import requests
import streamlit as st

# ------------------------------------------------------------
# LOOPMIND — Circular Design Intelligence
# Local AI: Ollama + Qwen2.5 1.5B (or another installed model)
# ------------------------------------------------------------

APP_DIR = Path(__file__).parent
DATA_FILE = APP_DIR / "loopmind_data.json"
DEFAULT_MODEL = "qwen2.5:1.5b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


def setting(name: str, default: str = "") -> str:
    """Read a setting from the environment or Streamlit secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        # Streamlit raises when no local secrets.toml exists.
        return default


OLLAMA_BASE_URL = setting("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")
OLLAMA_HEADERS = {}
access_client_id = setting("CF_ACCESS_CLIENT_ID")
access_client_secret = setting("CF_ACCESS_CLIENT_SECRET")
if access_client_id and access_client_secret:
    OLLAMA_HEADERS = {
        "CF-Access-Client-Id": access_client_id,
        "CF-Access-Client-Secret": access_client_secret,
    }

SYSTEM_PROMPT = """You are LOOPMIND, a careful circular-design partner for school and community projects.
Use the user's available materials and constraints first. Prefer repair, reuse and repurposing over buying new items.
Never suggest burning or melting plastic, unsafe cutting, electrical projects, chemical processes, or reusing containers that held chemicals.
Do not invent prices, carbon savings, water savings, recycling rates or other environmental statistics.
Clearly separate materials the user has from extra materials they may need.
Be honest about uncertainty, durability and limitations. Give practical, age-appropriate ideas and include safety checks.
"""

# ------------------------- PAGE + STYLE --------------------
st.set_page_config(
    page_title="LOOPMIND | Circular Design Intelligence",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root {
        --ink:#24332b; --muted:#69766d; --sage:#7e9382; --sage-dark:#3f5c49;
        --paper:#f6f5ef; --card:#ffffff; --line:#e4e7de;
        --soft:#edf1e9; --sand:#eee6d8; --gold:#bd9c68;
      }
      html, body, [data-testid="stAppViewContainer"] { background:var(--paper); }
      .stApp { background:linear-gradient(180deg,#f7f6f1 0%,#f2f4ee 100%); color:var(--ink); }
      [data-testid="stHeader"] { background:rgba(247,246,241,.88); }
      .block-container { max-width:1260px; padding:1.65rem 2.25rem 3.4rem; }
      h1,h2,h3,h4 { color:var(--ink) !important; letter-spacing:-.035em; }
      h1 { font-size:clamp(2.2rem,4.3vw,3.55rem) !important; line-height:1.03 !important; font-weight:760 !important; }
      h2 { font-size:1.65rem !important; font-weight:720 !important; }
      h3 { font-size:1.15rem !important; font-weight:700 !important; }
      p,li,label,[data-testid="stMarkdownContainer"] { color:#3f4c43; }
      [data-testid="stSidebar"] { background:#eef0e8; border-right:1px solid #e0e4da; }
      [data-testid="stSidebar"] > div:first-child { padding-top:1.35rem; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#647168; }
      [data-testid="stSidebar"] hr { border-color:#dce2d8; margin:1.15rem 0; }
      [data-testid="stRadio"] label { font-size:.94rem; padding:.15rem 0; }
      [data-testid="stRadio"] label p { color:#34463a !important; font-weight:560; }
      .brand-block { padding:.35rem .1rem 1rem; }
      .brand-row { display:flex; align-items:center; gap:10px; }
      .brand-symbol { width:38px;height:38px;border-radius:13px;background:#3f5c49;color:#fff;display:flex;align-items:center;justify-content:center;font-size:21px;box-shadow:0 5px 14px rgba(50,75,57,.15); }
      .brand-name { font-size:1.55rem; font-weight:800; letter-spacing:-.065em; color:#26382d; }
      .brand-name span { color:#78917d; }
      .brand-sub { margin-top:7px; font-size:.68rem; letter-spacing:.13em; font-weight:700; color:#78867b; }
      .brand-tag { display:inline-block;margin-top:13px;padding:5px 9px;border-radius:99px;background:#e0e8dd;color:#48624e;font-size:.65rem;font-weight:750;letter-spacing:.08em; }
      .hero { position:relative; overflow:hidden; display:grid; grid-template-columns:minmax(0,1.45fr) minmax(230px,.75fr); gap:1.2rem; align-items:center; background:linear-gradient(116deg,#e8eee6 0%,#edf0e8 56%,#f2ece1 100%); border:1px solid #dfe6dc; border-radius:26px; padding:2.25rem 2.4rem; margin:.25rem 0 1.25rem; box-shadow:0 12px 32px rgba(42,62,48,.045); }
      .hero-copy { position:relative; z-index:2; }
      .eyebrow { display:inline-flex;align-items:center;gap:8px;color:#687f6d;font-size:.70rem;font-weight:800;letter-spacing:.16em;text-transform:uppercase;margin-bottom:1rem; }
      .eyebrow-dot { width:7px;height:7px;border-radius:50%;background:#77927b;box-shadow:0 0 0 4px rgba(119,146,123,.13); }
      .hero h1 { margin:.1rem 0 .8rem !important; max-width:740px; }
      .hero h1 em { color:#66806b;font-style:normal; }
      .hero p { max-width:680px;color:#607067 !important;font-size:1.02rem;line-height:1.65;margin-bottom:1.1rem; }
      .hero-chips { display:flex;flex-wrap:wrap;gap:8px;margin-top:1.15rem; }
      .hero-chips span { border:1px solid #d3ddd1;background:rgba(255,255,255,.57);color:#526b58;border-radius:99px;padding:6px 10px;font-size:.72rem;font-weight:650; }
      .hero-art { min-height:220px; position:relative; display:flex;align-items:center;justify-content:center; }
      .art-halo { position:absolute;width:218px;height:218px;border-radius:50%;background:radial-gradient(circle,#faf8f0 0%,#e1e9dc 65%,rgba(225,233,220,0) 72%); }
      .art-orbit { position:absolute;width:245px;height:105px;border:1px solid rgba(100,126,104,.32);border-radius:50%;transform:rotate(-24deg); }
      .art-pot { position:absolute;top:111px;width:118px;height:82px;background:linear-gradient(120deg,#d3c1a2,#bda788);clip-path:polygon(7% 0,93% 0,80% 100%,20% 100%);border:1px solid #aa9576;box-shadow:0 15px 25px rgba(97,82,61,.14); }
      .art-soil { position:absolute;top:105px;width:118px;height:18px;border-radius:50%;background:#806e58;border:3px solid #d9c9ad;z-index:3; }
      .art-stem { position:absolute;top:42px;width:4px;height:76px;background:#637e66;border-radius:4px;z-index:4;transform:rotate(2deg); }
      .art-leaf { position:absolute;width:53px;height:27px;background:linear-gradient(135deg,#9bb19a,#66876d);border-radius:100% 0 100% 0;z-index:5; }
      .art-leaf.left { top:63px;left:calc(50% - 58px);transform:rotate(19deg); }
      .art-leaf.right { top:42px;left:calc(50% + 2px);transform:rotate(75deg) scaleX(-1); }
      .art-label { position:absolute;bottom:3px;right:5px;color:#708174;font-size:.62rem;font-weight:800;letter-spacing:.14em; }
      .feature-row { display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:0 0 1.5rem; }
      .feature-pill { display:flex;align-items:center;gap:11px;background:rgba(255,255,255,.72);border:1px solid var(--line);border-radius:15px;padding:13px 15px; }
      .feature-num { width:30px;height:30px;display:flex;align-items:center;justify-content:center;border-radius:10px;background:#e8eee5;color:#49634f;font-weight:800;font-size:.73rem; }
      .feature-title { color:#34463a;font-size:.83rem;font-weight:750; }
      .feature-desc { color:#829087;font-size:.69rem;margin-top:2px; }
      .section-kicker { color:#849186;font-size:.69rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;margin-bottom:.4rem; }
      .section-title { color:#2c4033;font-size:1.45rem;font-weight:760;letter-spacing:-.04em;margin-bottom:.25rem; }
      .section-desc { color:#758178;font-size:.88rem;margin-bottom:1rem; }
      div[data-testid="stForm"] { background:#fff;border:1px solid var(--line);padding:1.35rem 1.4rem 1.15rem;border-radius:20px;box-shadow:0 8px 24px rgba(39,57,44,.035); }
      div[data-testid="stTextArea"] textarea, div[data-testid="stTextInput"] input, div[data-testid="stSelectbox"] div[role="combobox"] { background:#fbfcf9;border:1px solid #dfe5dc;border-radius:11px;color:#314137; }
      div[data-testid="stTextArea"] textarea:focus, div[data-testid="stTextInput"] input:focus { border-color:#829b86;box-shadow:0 0 0 2px rgba(130,155,134,.13); }
      div.stButton > button, div[data-testid="stFormSubmitButton"] button, div[data-testid="stDownloadButton"] button { border-radius:12px;min-height:2.75rem;font-weight:680;transition:all .18s ease; }
      div.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] button[kind="primary"] { background:#405f49;border:1px solid #405f49;color:#fff;box-shadow:0 5px 12px rgba(58,87,65,.14); }
      div.stButton > button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover { background:#304d39;border-color:#304d39;transform:translateY(-1px); }
      div.stButton > button:not([kind="primary"]), div[data-testid="stDownloadButton"] button { background:#fff;border:1px solid #dce4da;color:#3f5b46; }
      [data-testid="stMetric"] { background:#fff;border:1px solid var(--line);padding:15px 17px;border-radius:16px;box-shadow:0 5px 18px rgba(39,57,44,.03); }
      [data-testid="stMetricLabel"] { color:#78857b !important;font-size:.76rem; }
      [data-testid="stMetricValue"] { color:#304b38 !important;font-weight:760; }
      [data-testid="stVerticalBlockBorderWrapper"] { background:#fff;border:1px solid var(--line);border-radius:17px;padding: .9rem 1rem;box-shadow:0 5px 18px rgba(39,57,44,.025); }
      [data-testid="stExpander"] { background:#fff;border:1px solid var(--line);border-radius:13px; }
      .idea-index { color:#829584;font-size:.69rem;font-weight:800;letter-spacing:.13em;text-transform:uppercase; }
      .trust-note { background:#edf2e9;border:1px solid #dfe8dc;border-radius:13px;padding:12px 14px;color:#536b58;font-size:.8rem; }
      .footer { border-top:1px solid #e1e5dc;padding-top:1rem;margin-top:2.2rem;color:#879187;font-size:.74rem;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap; }
      @media (max-width: 850px) { .hero {grid-template-columns:1fr;padding:1.6rem;} .hero-art {min-height:170px;} .feature-row {grid-template-columns:1fr;} }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- DATA HELPERS --------------------
def load_data() -> dict[str, list[dict[str, Any]]]:
    """Load the local impact log. Start empty when no file exists yet."""
    if not DATA_FILE.exists():
        return {"impact_records": []}
    try:
        with DATA_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
        records = data.get("impact_records", [])
        return {"impact_records": records if isinstance(records, list) else []}
    except (OSError, json.JSONDecodeError, AttributeError):
        return {"impact_records": []}


def save_data(data: dict[str, Any]) -> None:
    """Save records on this computer; no external database is used."""
    with DATA_FILE.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def initialise_state() -> None:
    defaults = {
        "ideas": [],
        "brief": {},
        "selected_idea": None,
        "blueprint": None,
        "impact_data": load_data(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialise_state()

# ------------------------- AI HELPERS ----------------------
def ollama_chat(prompt: str, model: str, json_mode: bool = False) -> str:
    """Send one request to Ollama running on this computer."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.35, "num_predict": 1100},
    }
    if json_mode:
        payload["format"] = "json"

    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat", json=payload,
        headers=OLLAMA_HEADERS, timeout=240,
    )
    response.raise_for_status()
    result = response.json()
    content = result.get("message", {}).get("content", "")
    if not content.strip():
        raise ValueError("The model returned an empty response.")
    return content


def generate_ideas(brief: dict[str, str], model: str) -> list[dict[str, str]]:
    prompt = f"""Use the project brief below to propose exactly three DIFFERENT, realistic circular-design ideas.

PROJECT BRIEF
Materials and quantities: {brief['materials']}
What is needed: {brief['need']}
Budget: {brief['budget']}
Tools available: {brief['tools']}
Who will build it: {brief['builder']}

Return valid JSON with this exact structure:
{{"ideas":[{{"name":"short name","summary":"2 short sentences","cost":"qualitative estimate only","difficulty":"Easy/Medium","durability":"realistic estimate","materials_required":"materials already available","extra_materials":"anything not listed by the user","human_value":"what the person/team decides or does","limits":"one honest limitation","safety":"specific safety check"}}]}}

Return exactly 3 ideas. Prefer solutions that directly answer the need. If the requested outcome is unsuitable for the available materials, explain that in the limitations and suggest a safer alternative. Do not invent numeric environmental benefits."""

    raw = ollama_chat(prompt, model, json_mode=True)
    data = json.loads(raw)
    ideas = data.get("ideas")
    if not isinstance(ideas, list) or len(ideas) < 1:
        raise ValueError("The AI response did not contain an ideas list.")

    required = ["name", "summary", "cost", "difficulty", "durability",
                "materials_required", "extra_materials", "human_value", "limits", "safety"]
    cleaned: list[dict[str, str]] = []
    for item in ideas[:3]:
        if not isinstance(item, dict):
            continue
        cleaned.append({field: str(item.get(field, "Not provided")) for field in required})
    if not cleaned:
        raise ValueError("The AI response did not contain any usable project ideas.")
    return cleaned


def generate_blueprint(brief: dict[str, str], idea: dict[str, str], model: str) -> dict[str, Any]:
    prompt = f"""Create a concise, beginner-friendly project blueprint for the selected design.

USER BRIEF
Materials: {brief['materials']}
Need: {brief['need']}
Budget: {brief['budget']}
Tools: {brief['tools']}
Builder: {brief['builder']}

SELECTED IDEA
{json.dumps(idea, ensure_ascii=False)}

Return valid JSON with this structure:
{{"overview":"short paragraph","materials":["item"],"tools":["item"],"steps":["step 1","step 2"],"time":"honest approximate time","difficulty":"Easy/Medium","safety":["precaution"],"test":"simple way to test the result","limitations":["limitation"],"improvements":["possible improvement"]}}

Do not add complex steps, unsafe cutting, heating, chemicals or electrical work. Identify extra materials. Avoid unsupported claims such as guaranteed biodegradability or measured carbon savings."""
    raw = ollama_chat(prompt, model, json_mode=True)
    data = json.loads(raw)
    required = ["overview", "materials", "tools", "steps", "time", "difficulty", "safety", "test", "limitations", "improvements"]
    for field in required:
        if field not in data:
            raise ValueError(f"The blueprint is missing the '{field}' field.")
    for field in ["materials", "tools", "steps", "safety", "limitations", "improvements"]:
        if not isinstance(data[field], list):
            data[field] = [str(data[field])]
    return data


def check_ollama(model: str) -> tuple[bool, str]:
    try:
        response = requests.get(
            f"{OLLAMA_BASE_URL}/api/tags", headers=OLLAMA_HEADERS, timeout=10
        )
        response.raise_for_status()
        model_names = [item.get("name", "") for item in response.json().get("models", [])]
        match = any(name == model or name.startswith(model + "-") for name in model_names)
        if match:
            return True, f"Ollama is running; model '{model}' is available."
        return False, f"Ollama is running, but '{model}' was not found. Run: ollama pull {model}"
    except requests.RequestException:
        return False, "Ollama is not reachable. Start Ollama, then try again."

# ------------------------- VISUAL GENERATOR ----------------
def make_concept_image(title: str) -> bytes:
    """Create a simple downloadable vector-style concept illustration with Matplotlib.

    This is a programmatic schematic, not an AI-generated photograph or engineering drawing.
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=160)
    fig.patch.set_facecolor("#F5F4EF")
    ax.set_facecolor("#F5F4EF")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Ground line and soft background panel
    ax.add_patch(Rectangle((0.35, 0.35), 9.3, 5.3, facecolor="#ECEDE6", edgecolor="#D9DED4", linewidth=1.2, zorder=0))
    ax.plot([1.0, 9.0], [1.25, 1.25], color="#AAB5A8", linewidth=1.2, zorder=1)

    name = title.lower()
    if "bottle" in name or "planter" in name:
        # Reusable bottle/planter schematic
        ax.add_patch(Rectangle((4.12, 1.35), 1.75, 2.3, facecolor="#B7C8B5", edgecolor="#526D5B", linewidth=2, zorder=3))
        ax.add_patch(Ellipse((4.995, 3.65), 1.75, 0.30, facecolor="#D9E2D5", edgecolor="#526D5B", linewidth=1.5, zorder=4))
        ax.add_patch(Ellipse((4.995, 3.50), 1.35, 0.18, facecolor="#8C755E", edgecolor="none", zorder=5))
        ax.plot([5.0, 5.0], [3.55, 4.65], color="#526D5B", linewidth=3, zorder=6)
        ax.add_patch(Ellipse((4.58, 4.25), 0.85, 0.35, angle=30, facecolor="#78947D", edgecolor="#526D5B", zorder=7))
        ax.add_patch(Ellipse((5.42, 4.45), 0.85, 0.35, angle=-30, facecolor="#91A88E", edgecolor="#526D5B", zorder=7))
        ax.text(5, 0.72, "REUSABLE PLANTER CONCEPT", ha="center", color="#526D5B", fontsize=9, weight="bold")
    elif "organizer" in name or "holder" in name:
        ax.add_patch(Polygon([[3.3, 1.35], [6.7, 1.35], [6.25, 3.55], [3.75, 3.55]], closed=True, facecolor="#C9B99F", edgecolor="#796A56", linewidth=2, zorder=3))
        for x in [4.15, 5.0, 5.85]:
            ax.plot([x, x], [1.45, 3.4], color="#9C896E", linewidth=1.5, zorder=4)
        ax.text(5, 0.72, "REUSED CARDBOARD ORGANIZER", ha="center", color="#796A56", fontsize=9, weight="bold")
    else:
        # Newspaper seedling pot (the first LOOPMIND concept)
        ax.add_patch(Polygon([[3.85, 1.45], [6.15, 1.45], [5.75, 3.65], [4.25, 3.65]], closed=True, facecolor="#D9C9AD", edgecolor="#8C765A", linewidth=2, zorder=3))
        ax.add_patch(Ellipse((5.0, 3.62), 1.90, 0.33, facecolor="#E6D8C1", edgecolor="#8C765A", linewidth=1.5, zorder=4))
        ax.add_patch(Ellipse((5.0, 3.68), 1.40, 0.18, facecolor="#806D56", edgecolor="none", zorder=5))
        ax.plot([5.0, 5.0], [3.70, 5.0], color="#5E795F", linewidth=3, zorder=6)
        ax.add_patch(Ellipse((4.55, 4.55), 0.95, 0.38, angle=28, facecolor="#78947D", edgecolor="#526D5B", zorder=7))
        ax.add_patch(Ellipse((5.45, 4.72), 0.95, 0.38, angle=-28, facecolor="#91A88E", edgecolor="#526D5B", zorder=7))
        ax.add_patch(Ellipse((4.55, 4.55), 0.95, 0.38, angle=28, facecolor="#78947D", edgecolor="#526D5B", zorder=7))
        # Fold lines on the paper pot
        ax.plot([4.1, 5.9], [2.0, 2.0], color="#B19A79", linewidth=0.8, zorder=8)
        ax.plot([4.2, 5.8], [2.6, 2.6], color="#B19A79", linewidth=0.8, zorder=8)
        ax.text(5, 0.72, "NEWSPAPER SEEDLING POT", ha="center", color="#796A56", fontsize=9, weight="bold")

    ax.text(0.8, 5.2, "LOOPMIND / CONCEPT STUDY", color="#647667", fontsize=8, weight="bold")
    ax.text(0.8, 4.82, title[:48], color="#29332D", fontsize=13, weight="bold")
    ax.text(0.8, 0.52, "Illustrative schematic • verify materials and dimensions before making", color="#68736B", fontsize=7)

    image = io.BytesIO()
    fig.savefig(image, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return image.getvalue()

# ------------------------- NAVIGATION ----------------------
with st.sidebar:
    st.markdown(
        """<div class="brand-block">
          <div class="brand-row"><div class="brand-symbol">↻</div><div class="brand-name">loopmind<span>.</span></div></div>
          <div class="brand-sub">THINK CIRCULAR. CREATE SUSTAINABLY.</div>
          <div class="brand-tag">LOCAL AI DESIGN STUDIO</div>
        </div>""",
        unsafe_allow_html=True,
        
    )
    st.image(
        "assets/logo.png",
        width=150,
    )
    st.caption("THINK CIRCULAR. CREATE SUSTAINABLY.")
    st.divider()
    page = st.radio("WORKSPACE", ["Discover", "Design Studio", "Impact Ledger", "About & Ethics"])
    st.divider()
    st.markdown("**Local AI engine**")
    model = st.text_input("Ollama model", value=DEFAULT_MODEL, help="Must match a model installed with Ollama.")
    if st.button("Check AI connection", use_container_width=True):
        ok, message = check_ollama(model.strip())
        (st.success if ok else st.warning)(message)
    if "localhost" in OLLAMA_BASE_URL or "127.0.0.1" in OLLAMA_BASE_URL:
        st.caption("AI runs through Ollama on this computer.")
    else:
        st.caption("AI requests are sent to the configured Ollama server over HTTPS.")

# ------------------------- DISCOVER ------------------------
if page == "Discover":
    st.markdown(
        """<section class="hero">
          <div class="hero-copy">
            <div class="eyebrow"><span class="eyebrow-dot"></span> CIRCULAR DESIGN INTELLIGENCE</div>
            <h1>Every material<br><em>has another story.</em></h1>
            <p>Connect what you already have with what you actually need. LOOPMIND helps people discover useful second lives for everyday materials — with AI as a creative partner and humans in control.</p>
            <div class="hero-chips"><span>Material-first thinking</span><span>Human-guided AI</span><span>Practical reuse</span></div>
          </div>
          <div class="hero-art" aria-label="Illustration of a seedling growing from a reused paper pot">
            <div class="art-halo"></div><div class="art-orbit"></div>
            <div class="art-stem"></div><div class="art-leaf left"></div><div class="art-leaf right"></div>
            <div class="art-soil"></div><div class="art-pot"></div>
            <div class="art-label">A SECOND LIFE / 001</div>
          </div>
        </section>
        <div class="feature-row">
          <div class="feature-pill"><div class="feature-num">01</div><div><div class="feature-title">Start with what you have</div><div class="feature-desc">Materials, quantities and constraints</div></div></div>
          <div class="feature-pill"><div class="feature-num">02</div><div><div class="feature-title">Explore new possibilities</div><div class="feature-desc">AI suggests practical directions</div></div></div>
          <div class="feature-pill"><div class="feature-num">03</div><div><div class="feature-title">Choose with human judgement</div><div class="feature-desc">Review, test and refine each idea</div></div></div>
        </div>
        <div class="section-kicker">YOUR PROJECT BRIEF</div>
        <div class="section-title">What do you have in mind?</div>
        <div class="section-desc">A little detail helps LOOPMIND make more relevant suggestions.</div>""",
        unsafe_allow_html=True,
    )

    with st.form("discover_form"):
        col1, col2 = st.columns(2)
        with col1:
            materials = st.text_area(
                "01 / What materials do you have?",
                value="20 sheets of plain, non-glossy newspaper; 10 cardboard tubes; 6 clean plastic bottles",
                height=115,
                help="Include quantities and condition where possible.",
            )
            budget = st.text_input("Budget", "Under ₹100")
        with col2:
            need = st.text_area(
                "02 / What do you need?",
                value="Low-cost temporary seedling pots for our school garden",
                height=115,
            )
            tools = st.text_input("Tools available", "Small jar, tray, soil and seeds")
        builder = st.selectbox("Who will make the project?", ["Students with a teacher", "Adults", "Young children with adults"])
        submitted = st.form_submit_button("Discover design possibilities", type="primary", use_container_width=True)

    if submitted:
        if not materials.strip() or not need.strip():
            st.error("Please enter both your materials and your need.")
        elif not model.strip():
            st.error("Enter the name of an installed Ollama model in the sidebar.")
        else:
            brief = {"materials": materials.strip(), "need": need.strip(), "budget": budget.strip(), "tools": tools.strip(), "builder": builder}
            ok, message = check_ollama(model.strip())
            if not ok:
                st.error(message)
            else:
                try:
                    with st.spinner("LOOPMIND is comparing possible second-life designs..."):
                        ideas = generate_ideas(brief, model.strip())
                    st.session_state.brief = brief
                    st.session_state.ideas = ideas
                    st.session_state.selected_idea = None
                    st.session_state.blueprint = None
                    st.success("Ideas generated by the configured Ollama model. Review them before selecting one.")
                except requests.RequestException as exc:
                    st.error(f"Could not reach Ollama: {exc}")
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    st.error(f"The AI response could not be processed: {exc}")

    if st.session_state.ideas:
        st.divider()
        st.markdown('<div class="section-kicker">AI-GENERATED OPTIONS</div><div class="section-title">Three directions to explore.</div><div class="section-desc">Compare the trade-offs, then choose the idea that makes sense for your materials and context.</div>', unsafe_allow_html=True)
        st.caption("These are AI-generated suggestions, not verified engineering instructions.")
        cols = st.columns(len(st.session_state.ideas))
        for index, (col, idea) in enumerate(zip(cols, st.session_state.ideas)):
            with col:
                with st.container(border=True):
                    st.markdown(f'<div class="idea-index">CONCEPT {index + 1:02d}</div>', unsafe_allow_html=True)
                    st.markdown(f"#### {idea['name']}")
                    st.write(idea["summary"])
                    st.markdown(f"**Cost:** {idea['cost']}")
                    st.markdown(f"**Difficulty:** {idea['difficulty']}")
                    st.markdown(f"**Durability:** {idea['durability']}")
                    with st.expander("Materials and limitations"):
                        st.write("**Available materials:**", idea["materials_required"])
                        st.write("**Additional materials:**", idea["extra_materials"])
                        st.write("**Limitations:**", idea["limits"])
                        st.write("**Safety:**", idea["safety"])
                    if st.button("Select this design", key=f"select_{index}", use_container_width=True):
                        st.session_state.selected_idea = idea
                        st.session_state.blueprint = None
                        st.session_state.active_page_hint = "Design Studio"
                        st.success(f"Selected: {idea['name']}. Open Design Studio from the sidebar.")

# ------------------------- DESIGN STUDIO -------------------
elif page == "Design Studio":
    st.markdown('<div class="hero"><div class="hero-copy"><div class="eyebrow"><span class="eyebrow-dot"></span> FROM CONCEPT TO PRACTICAL TEST</div><h1>Make the idea<br><em>real enough to test.</em></h1><p>Turn a selected concept into a clear, beginner-friendly draft blueprint. Your team reviews the materials, checks safety and decides what to build.</p><div class="hero-chips"><span>Step-by-step plan</span><span>Human safety check</span><span>Test and improve</span></div></div><div class="hero-art"><div class="art-halo"></div><div class="art-orbit"></div><div class="art-stem"></div><div class="art-leaf left"></div><div class="art-leaf right"></div><div class="art-soil"></div><div class="art-pot"></div><div class="art-label">DESIGN / TEST / REFINE</div></div></div>', unsafe_allow_html=True)
    idea = st.session_state.selected_idea
    brief = st.session_state.brief

    if not idea or not brief:
        st.info("First generate ideas in Discover and select one design.")
    else:
        st.subheader(idea["name"])
        st.write(idea["summary"])
        st.caption(f"Budget: {brief['budget']}  ·  Difficulty: {idea['difficulty']}  ·  Durability: {idea['durability']}")
        if st.button("Generate project blueprint", type="primary", use_container_width=True):
            try:
                with st.spinner("Preparing a beginner-friendly blueprint..."):
                    st.session_state.blueprint = generate_blueprint(brief, idea, model.strip())
            except requests.RequestException as exc:
                st.error(f"Could not reach Ollama: {exc}")
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                st.error(f"The blueprint response could not be processed: {exc}")

        blueprint = st.session_state.blueprint
        if blueprint:
            st.divider()
            st.success("Blueprint draft generated. Check materials and safety before building.")
            st.markdown("### Project overview")
            st.write(blueprint["overview"])
            metric1, metric2 = st.columns(2)
            metric1.metric("Estimated making time", str(blueprint["time"]))
            metric2.metric("Difficulty", str(blueprint["difficulty"]))

            left, right = st.columns([1.1, 0.9])
            with left:
                st.markdown("### Materials")
                for item in blueprint["materials"]:
                    st.write(f"- {item}")
                st.markdown("### Tools")
                for item in blueprint["tools"]:
                    st.write(f"- {item}")
                st.markdown("### Construction steps")
                for number, step in enumerate(blueprint["steps"], 1):
                    with st.container(border=True):
                        st.markdown(f"**Step {number:02d}**")
                        st.write(step)
            with right:
                st.markdown("### Concept illustration")
                image_bytes = make_concept_image(idea["name"])
                st.image(image_bytes, use_container_width=True)
                st.caption("Programmatically generated schematic illustration; not an AI photograph or scale engineering drawing.")
                st.download_button("Download concept image (PNG)", image_bytes, file_name="loopmind_concept.png", mime="image/png", use_container_width=True)
                st.markdown("### Safety checks")
                for item in blueprint["safety"]:
                    st.write(f"- {item}")
                st.markdown("### Test the design")
                st.write(blueprint["test"])

            with st.expander("Limitations and improvements"):
                st.markdown("**Limitations**")
                for item in blueprint["limitations"]:
                    st.write(f"- {item}")
                st.markdown("**Possible improvements**")
                for item in blueprint["improvements"]:
                    st.write(f"- {item}")

            markdown = f"# LOOPMIND Blueprint: {idea['name']}\n\n## Overview\n{blueprint['overview']}\n\n## Materials\n" + "\n".join(f"- {x}" for x in blueprint["materials"]) + "\n\n## Tools\n" + "\n".join(f"- {x}" for x in blueprint["tools"]) + "\n\n## Steps\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(blueprint["steps"], 1)) + "\n\n## Safety\n" + "\n".join(f"- {x}" for x in blueprint["safety"]) + "\n\n## Test\n" + str(blueprint["test"]) + "\n\n## Limitations\n" + "\n".join(f"- {x}" for x in blueprint["limitations"])
            st.download_button("Download full blueprint (Markdown)", markdown, file_name="loopmind_blueprint.md", mime="text/markdown")

            st.divider()
            st.markdown("### Human review and design iteration")
            st.write("The AI proposes. The team checks material suitability, tries a small test, records the outcome and decides what to change.")
            feedback = st.text_area("What happened when you tested the design?", placeholder="Example: The paper softened quickly after watering.")
            if st.button("Generate an improved version"):
                if not feedback.strip():
                    st.warning("Enter an observation from a real test first.")
                else:
                    improvement_prompt = f"Selected design: {idea['name']}\nOriginal blueprint: {json.dumps(blueprint, ensure_ascii=False)}\nHuman test observation: {feedback}\nRevise the blueprint. Explain what changed and why. Return plain text with headings. Do not claim the revision is tested."
                    try:
                        with st.spinner("Using your test feedback to suggest a revision..."):
                            revised = ollama_chat(improvement_prompt, model.strip(), json_mode=False)
                        st.markdown("#### AI revision suggestion")
                        st.markdown(revised)
                    except requests.RequestException as exc:
                        st.error(f"Could not reach Ollama: {exc}")

# ------------------------- IMPACT LEDGER -------------------
elif page == "Impact Ledger":
    st.markdown("""<div class='hero'><div class='hero-copy'><div class='eyebrow'><span class='eyebrow-dot'></span> MEASURE WHAT YOU ACTUALLY DO</div><h1>Small actions.<br><em>Visible progress.</em></h1><p>Record completed reuse projects and measured quantities. LOOPMIND keeps the evidence transparent — no invented carbon savings or inflated impact claims.</p><div class='hero-chips'><span>Measured entries</span><span>Transparent totals</span><span>Local records</span></div></div><div class='hero-art'><div class='art-halo'></div><div class='art-orbit'></div><div class='art-stem'></div><div class='art-leaf left'></div><div class='art-leaf right'></div><div class='art-soil'></div><div class='art-pot'></div><div class='art-label'>MEASURED / VERIFIED</div></div></div>""", unsafe_allow_html=True)
    records = st.session_state.impact_data["impact_records"]
    total_projects = len(records)
    total_outputs = sum(int(row.get("items_made", 0)) for row in records)
    m1, m2 = st.columns(2)
    m1.metric("Completed project records", total_projects)
    m2.metric("Items made (recorded)", total_outputs)

    with st.form("impact_form"):
        st.subheader("Record a completed project")
        project_name = st.text_input("Project name", value=(st.session_state.selected_idea or {}).get("name", "Newspaper seedling pots"))
        material_name = st.text_input("Material actually reused", "Plain newspaper")
        c1, c2, c3 = st.columns(3)
        with c1:
            quantity = st.number_input("Quantity reused", min_value=0.0, value=10.0, step=1.0)
        with c2:
            unit = st.selectbox("Unit", ["sheets", "pieces", "bottles", "grams", "kilograms", "metres"])
        with c3:
            items_made = st.number_input("Items made", min_value=0, value=5, step=1)
        verified = st.checkbox("Our team actually completed this and checked the quantities.")
        record_clicked = st.form_submit_button("Save verified record")

    if record_clicked:
        if not project_name.strip() or not material_name.strip():
            st.error("Enter the project and material names.")
        elif not verified:
            st.warning("Tick the verification box only after your team has completed and checked the project.")
        elif quantity <= 0 or items_made <= 0:
            st.warning("Enter quantities greater than zero.")
        else:
            record = {"date": date.today().isoformat(), "project": project_name.strip(), "material": material_name.strip(), "quantity": float(quantity), "unit": unit, "items_made": int(items_made), "verified": True}
            st.session_state.impact_data["impact_records"].append(record)
            save_data(st.session_state.impact_data)
            st.success("Verified project record saved on this computer.")
            st.rerun()

    if records:
        st.divider()
        st.subheader("Recorded material reuse")
        df = pd.DataFrame(records)
        df["material_unit"] = df["material"].astype(str) + " (" + df["unit"].astype(str) + ")"
        material_totals = df.groupby("material_unit", as_index=True)["quantity"].sum()
        st.bar_chart(material_totals)
        st.caption("Bars are grouped by material and unit. Different units are not added together.")
        project_totals = df.groupby("project", as_index=True)["items_made"].sum()
        st.subheader("Items made by project")
        st.bar_chart(project_totals)
        st.dataframe(df.drop(columns=["material_unit"]), use_container_width=True, hide_index=True)
        csv = df.drop(columns=["material_unit"]).to_csv(index=False).encode("utf-8")
        st.download_button("Download impact records (CSV)", csv, file_name="loopmind_impact_records.csv", mime="text/csv")
    else:
        st.info("No completed projects have been recorded yet. Run a real project and log the measured quantities here.")

# ------------------------- ABOUT + ETHICS ------------------
elif page == "About & Ethics":
    st.markdown('<div class="hero"><div class="hero-copy"><div class="eyebrow"><span class="eyebrow-dot"></span> HUMAN + AI CO-CREATING THE FUTURE</div><h1>Good ideas need<br><em>human judgement.</em></h1><p>AI can widen the range of possibilities. People bring context, creativity, verification and responsibility. LOOPMIND is designed around that partnership.</p><div class="hero-chips"><span>AI proposes</span><span>People decide</span><span>Evidence matters</span></div></div><div class="hero-art"><div class="art-halo"></div><div class="art-orbit"></div><div class="art-stem"></div><div class="art-leaf left"></div><div class="art-leaf right"></div><div class="art-soil"></div><div class="art-pot"></div><div class="art-label">HUMAN × AI</div></div></div>', unsafe_allow_html=True)
    st.subheader("The sustainability challenge")
    st.write("Reusable materials are often discarded while schools and communities still need low-cost resources. LOOPMIND helps people explore practical second-life uses for materials they already have.")
    st.subheader("Human and AI roles")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Human contribution**")
        st.write("- Identify the real need and available materials.\n- Set budget, tools and user constraints.\n- Choose which AI suggestion is practical.\n- Check safety, build a prototype and record real results.\n- Decide whether a design should be changed or rejected.")
    with col2:
        st.markdown("**AI contribution**")
        st.write("- Suggest possible material-to-need matches.\n- Organise a draft materials list and steps.\n- Explain limitations and alternatives.\n- Suggest revisions based on human test feedback.\n- It does not certify safety or verify environmental impact.")
    st.subheader("Ethics and safeguards")
    st.write("- Do not use containers that held chemicals or unknown substances.\n- Do not burn, melt or chemically treat plastics.\n- Use adult supervision for any cutting or tool use.\n- Check local material and recycling guidance.\n- Treat AI output as a draft; verify it before making anything.\n- Do not claim carbon, water or waste savings without measured evidence.")
    st.subheader("Environmental and social impact")
    st.write("The Impact Ledger records materials and items only after a team confirms the work was completed. LOOPMIND does not convert these entries into unsupported carbon-savings claims.")
    collaboration = """# Human–AI Collaboration Statement — LOOPMIND

## AI tools used
- Local model runner: Ollama (record the actual version used).
- Model: record the exact model name and tag shown by `ollama list`.
- AI use: generating design alternatives, drafting project steps, and suggesting revisions after human test feedback.

## Human contributions
- The team selected the sustainability problem and defined the user requirements.
- The team designed the application workflow and user interface.
- The team selected materials, budget and practical constraints for each prompt.
- The team reviewed suggestions, checked safety and material suitability, and decided what to build.
- The team recorded impact figures only after measuring completed work.

## Validation and refinement
- Run the generated instructions through a human safety and feasibility review.
- Test a small prototype before claiming a design works.
- Record what happened and use observations to request a revision.
- Correct or reject inaccurate AI output.

## Team-specific details to complete before submission
- Team members and their actual responsibilities: [fill in]
- Exact model/version used: [fill in]
- Dates and examples of human testing: [fill in]
- Features personally implemented or modified by the team: [fill in]

Do not submit this template without completing the team-specific details and making sure it accurately describes the work performed.
"""
    st.download_button("Download Human–AI Collaboration Statement template", collaboration, file_name="HUMAN_AI_COLLABORATION.md", mime="text/markdown")

    readme = """# LOOPMIND

LOOPMIND is a Streamlit application that helps users explore second-life uses for available materials and real-world needs. It uses Ollama, locally by default.

## Run locally

1. Install Python 3.10 or newer.
2. Install the packages: `python -m pip install -r requirements.txt`
3. Install Ollama and pull the model you plan to use, for example: `ollama pull qwen2.5:1.5b`
4. Start Ollama.
5. Run: `python -m streamlit run app.py`

## Main workflow

1. Enter available materials, need, budget, tools and builder.
2. Ask the local AI model for three design suggestions.
3. Select a suggestion and generate a draft blueprint.
4. Create a schematic illustration and download the blueprint.
5. After a real project is completed, record measured material quantities in Impact Ledger.

## Important notes

- AI suggestions are drafts and must be checked by people before use.
- The concept image is generated programmatically using Matplotlib; it is not a text-to-image AI output or a scale engineering drawing.
- The Impact Ledger records user-verified quantities. It does not estimate carbon or water savings.
- Records are saved locally in `loopmind_data.json`.
- Ollama defaults to `http://localhost:11434`. Set `OLLAMA_BASE_URL` to use another endpoint.
- For Streamlit Community Cloud with Ollama on your PC, use a Cloudflare Tunnel protected by Access Service Auth and configure `OLLAMA_BASE_URL`, `CF_ACCESS_CLIENT_ID`, and `CF_ACCESS_CLIENT_SECRET` in Streamlit secrets. See the project README for setup details.
- If the Streamlit app is public, anyone who can open it may submit prompts that run on your Ollama machine. Only publish it publicly if you intend to provide that access; consider restricting who can view the app.
"""
    st.download_button("Download README", readme, file_name="README.md", mime="text/markdown")

# Footer
st.divider()
st.markdown('<div class="footer"><span>LOOPMIND · CIRCULAR DESIGN INTELLIGENCE</span><span>Human creativity × AI support · Every AI suggestion requires human review</span></div>', unsafe_allow_html=True)
