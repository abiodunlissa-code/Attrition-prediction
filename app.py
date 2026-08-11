from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from pandas.api.types import is_numeric_dtype


DATA_PATH = Path(__file__).with_name("WA_Fn-UseC_-HR-Employee-Attrition.csv")
TARGET = "Attrition"


st.set_page_config(page_title="Employee Attrition Predictor", page_icon="📊", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
	return pd.read_csv(DATA_PATH)


@st.cache_resource
def build_model(data: pd.DataFrame) -> Pipeline:
	features = data.drop(columns=TARGET)
	target = (data[TARGET] == "Yes").astype(int)
	categorical = features.select_dtypes(include=["object"]).columns.tolist()
	numeric = features.select_dtypes(exclude=["object"]).columns.tolist()

	preprocessing = ColumnTransformer(
		transformers=[
			("numeric", "passthrough", numeric),
			("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
		]
	)
	model = Pipeline(
		steps=[
			("preprocessing", preprocessing),
			("classifier", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")),
		]
	)
	model.fit(features, target)
	return model


def input_value(data: pd.DataFrame, column: str):
	series = data[column]
	if not is_numeric_dtype(series):
		options = sorted(series.dropna().unique().tolist())
		return st.selectbox(column, options, key=f"input_{column}")

	minimum = int(series.min())
	maximum = int(series.max())
	default = int(round(series.median()))
	return st.number_input(
		column,
		min_value=minimum,
		max_value=maximum,
		value=min(max(default, minimum), maximum),
		step=1,
		key=f"input_{column}",
	)


st.title("Employee Attrition Predictor")
st.caption("Estimate attrition risk using the IBM HR employee dataset.")

try:
	data = load_data()
	model = build_model(data)
except FileNotFoundError:
	st.error(f"Dataset not found: {DATA_PATH.name}")
	st.stop()

attrition_rate = (data[TARGET] == "Yes").mean()
metric_one, metric_two, metric_three = st.columns(3)
metric_one.metric("Employees", f"{len(data):,}")
metric_two.metric("Historical attrition", f"{attrition_rate:.1%}")
metric_three.metric("Model", "Random Forest")

st.subheader("Employee details")
feature_columns = data.drop(columns=TARGET).columns.tolist()
with st.form("prediction_form"):
	form_columns = st.columns(2)
	values = {}
	for index, column in enumerate(feature_columns):
		with form_columns[index % 2]:
			values[column] = input_value(data, column)
	submitted = st.form_submit_button("Predict attrition risk", type="primary", use_container_width=True)

if submitted:
	employee = pd.DataFrame([values], columns=feature_columns)
	probability = float(model.predict_proba(employee)[0, 1])
	prediction = "Likely to leave" if probability >= 0.5 else "Likely to stay"

	st.subheader("Prediction")
	result_column, probability_column = st.columns(2)
	result_column.success(prediction) if probability < 0.5 else result_column.warning(prediction)
	probability_column.metric("Estimated attrition probability", f"{probability:.1%}")
	st.progress(probability, text="Attrition risk")
