import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import streamlit as st

st.set_page_config(page_title="锂电池RUL预测系统", layout="wide", initial_sidebar_state="expanded")

# ---------- 页面样式 ----------
st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
    padding: 28px 32px; border-radius: 14px; color: white; margin-bottom: 20px;
}
.hero h1 { margin: 0; font-size: 28px; }
.hero p { margin: 6px 0 0 0; opacity: .85; font-size: 14px; }
.card {
    background: #f7f9fc; border-radius: 12px; padding: 18px;
    border-left: 5px solid #2a5298; text-align: center;
}
.card .label { font-size: 13px; color: #666; }
.card .value { font-size: 30px; font-weight: 700; margin-top: 4px; }
.card, .card * { color: #333333; }
.good { color: #2e7d32 !important; } .warn { color: #ef6c00 !important; } .blue { color: #1e3c72 !important; }
/* 侧边栏：白底深字，避免暗色主题下文字看不清 */
section[data-testid="stSidebar"] { background: #ffffff; }
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] .stRadio label,
section[data-testid="stSidebar"] .stNumberInput label,
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label { color: #222222 !important; }
section[data-testid="stSidebar"] .stRadio label,
section[data-testid="stSidebar"] .stNumberInput label,
section[data-testid="stSidebar"] .stSelectbox label { font-size: 15px; }
section[data-testid="stSidebar"] hr { border-color: #dddddd; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🔋 锂电池剩余使用寿命（RUL）预测系统</h1>
    <p>基于 NASA 电池老化数据 · ExtraTrees 回归模型 · 输入电池状态即可预测剩余可用循环次数</p>
</div>
""", unsafe_allow_html=True)

# ---------- 数据准备 ----------
@st.cache_data
def load_and_build(path="metadata.csv"):
    raw = pd.read_csv(path, encoding="utf-8")
    df = raw[raw["type"] == "discharge"].copy().reset_index(drop=True)
    df["Capacity"] = pd.to_numeric(df["Capacity"], errors="coerce")
    df["ambient_temperature"] = pd.to_numeric(df["ambient_temperature"], errors="coerce")
    df = df.sort_values(["battery_id", "test_id"]).reset_index(drop=True)
    df["cycle"] = df.groupby("battery_id").cumcount() + 1
    max_cycle = df.groupby("battery_id")["cycle"].max().to_dict()
    df["max_cycle"] = df["battery_id"].map(max_cycle)
    df["rul"] = df["max_cycle"] - df["cycle"]

    g = df.groupby("battery_id", sort=False)
    df["Capacity_roll5_mean"] = g["Capacity"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()).fillna(df["Capacity"])
    df["Capacity_roll5_std"] = g["Capacity"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=2).std()).fillna(0)
    df["Capacity_diff"] = g["Capacity"].diff().fillna(0)
    df["Capacity_hist_mean"] = g["Capacity"].transform(lambda s: s.expanding().mean())
    return df

df = load_and_build()

# ---------- 训练 ----------
@st.cache_resource
def train_model(df):
    feats_model = ["Capacity_hist_mean", "cycle", "ambient_temperature",
                   "Capacity", "Capacity_roll5_mean", "Capacity_diff"]
    train, test = train_test_split(df, test_size=0.2, random_state=42)
    model = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=1,
                                max_depth=None, random_state=42, n_jobs=-1)
    model.fit(train[feats_model], train["rul"])
    pred = np.clip(model.predict(test[feats_model]), 0, None)
    yte = test["rul"].values
    metrics = {
        "RMSE": np.sqrt(mean_squared_error(yte, pred)),
        "MAE": mean_absolute_error(yte, pred),
        "R2": r2_score(yte, pred),
    }
    return model, feats_model, metrics

model, feats_model, metrics = train_model(df)

# ---------- 概览 ----------
o1, o2, o3 = st.columns(3)
o1.metric("数据集电池数", f"{df['battery_id'].nunique()} 块")
o2.metric("放电样本数", f"{len(df)} 条")
o3.metric("测试集 R²", f"{metrics['R2']:.4f}")

# ---------- 使用方式选择 ----------
st.sidebar.header("🎛️ 预测参数")
mode = st.sidebar.radio("使用方式", ["数据集对照", "自由输入预测"])

if mode == "数据集对照":
    battery = st.sidebar.selectbox("选择电池编号", sorted(df["battery_id"].unique()))
    sub = df[df["battery_id"] == battery]
    cycle_max = int(sub["cycle"].max())
    cycle = st.sidebar.slider("当前循环次数", 1, cycle_max, min(60, cycle_max))
    row = sub[sub["cycle"] == cycle]
    if row.empty:
        nearest = sub.iloc[(sub["cycle"] - cycle).abs().argmin()]
        row = nearest.to_frame().T
    pred = float(np.clip(model.predict(row[feats_model])[0], 0, None))
    true_rul = int(row["rul"].iloc[0])
    cur_cap = float(row["Capacity"].iloc[0])

    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="card"><div class="label">预测剩余寿命 RUL</div><div class="value blue">{pred:.1f}</div><div class="label">次循环</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="card"><div class="label">真实剩余寿命（对照）</div><div class="value good">{true_rul}</div><div class="label">次循环</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="card"><div class="label">绝对误差</div><div class="value warn">{abs(pred - true_rul):.1f}</div><div class="label">次循环</div></div>', unsafe_allow_html=True)

    st.subheader(f"📈 {battery} 容量衰减曲线")
    chart = sub.set_index("cycle")[["Capacity"]]
    st.line_chart(chart, height=300)

else:
    # 自由输入：用户自己输入电池状态，模型直接预测
    st.sidebar.subheader("输入电池状态")
    cycle_in = st.sidebar.number_input("当前循环次数 cycle", min_value=1, max_value=600, value=80, step=1)
    cap_in = st.sidebar.number_input("当前放电容量 Capacity (Ah)", min_value=0.5, max_value=2.2, value=1.70, step=0.01)
    temp_in = st.sidebar.number_input("环境温度 (℃)", min_value=0, max_value=50, value=24, step=1)

    # 自由输入无历史轨迹，派生特征用当前值近似（均值取当前、变化量取0）
    X_free = pd.DataFrame([{
        "Capacity_hist_mean": cap_in,
        "cycle": cycle_in,
        "ambient_temperature": temp_in,
        "Capacity": cap_in,
        "Capacity_roll5_mean": cap_in,
        "Capacity_diff": 0.0,
    }])
    pred = float(np.clip(model.predict(X_free[feats_model])[0], 0, None))

    c1, c2 = st.columns(2)
    c1.markdown(f'<div class="card"><div class="label">预测剩余寿命 RUL</div><div class="value blue">{pred:.1f}</div><div class="label">次循环</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="card"><div class="label">说明</div><div class="value" style="font-size:15px;line-height:1.6">自由输入为模型估计值<br>无标准答案可对照</div></div>', unsafe_allow_html=True)

    st.info("输入范围建议：循环次数 1–600，容量 0.5–2.2 Ah，温度 0–50℃；超出范围预测仅供参考。")

st.subheader("📊 测试集模型指标")
st.dataframe(pd.DataFrame([metrics]).round(4), use_container_width=True)
st.caption("说明：本页面为加分演示；完整 10 模型训练与调参结果见 Jupyter Notebook，测试集指标反映模型泛化能力。")
