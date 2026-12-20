import io, csv, json
import numpy as np
import pandas as pd
import streamlit as st
from predictor import load_model, predict_scores, score_frame

st.set_page_config(page_title="TransactIQ", page_icon="📊", layout="wide")
@st.cache_data
def get_model():
    return load_model()
model = get_model()
st.sidebar.title("TransactIQ")
st.sidebar.caption("PRCP-1003 · Customer Transaction Prediction")
page = st.sidebar.radio("Navigation", ["Overview", "Customer prediction", "Batch scoring", "Model report"])
st.sidebar.markdown("**Model:** Gaussian Naive Bayes")
st.sidebar.caption("Educational capstone • Not for credit decisions")

if page == "Overview":
    st.title("Customer Transaction Prediction")
    st.write("Identify customers most likely to make a specified transaction using a trained classification model.")
    st.caption("Independent test set • 40,000 customers")
    for col, label, val in zip(st.columns(4),["Accuracy","ROC-AUC","Precision","Recall"],["90.60%","0.8881","53.04%","56.04%"]):
        col.metric(label,val)
    a,b=st.columns(2)
    with a:
        st.subheader("Dataset distribution")
        st.bar_chart(pd.DataFrame({"Customers":[179902,20098]},index=["No transaction","Transaction"]))
        st.caption("200,000 records • 200 numeric features • 10.049% positives")
    with b:
        st.subheader("Targeting lift")
        st.metric("Top-decile lift","5.44×")
        st.bar_chart(pd.DataFrame({"Positive rate (%)":[54.7,20.075,10.05]},index=["Top 10%","Next 10%","Random"]))
        st.caption("Top 10% of scored test customers contained 54.43% of all actual positives.")
    st.info("Use Customer prediction to try synthetic examples or provide all 200 features. Batch scoring accepts a CSV.")

elif page == "Customer prediction":
    st.title("Customer prediction")
    st.write("Paste 200 numeric values in var_0 through var_199 order, or load a synthetic example.")
    a,b,c=st.columns(3)
    if a.button("Low-score example"):
        st.session_state["vector"]=json.dumps(model["examples"][0]["values"])
        st.session_state.pop("single_score",None)
    if b.button("High-score example"):
        st.session_state["vector"]=json.dumps(model["examples"][1]["values"])
        st.session_state.pop("single_score",None)
    if c.button("Clear"):
        st.session_state["vector"]=""
        st.session_state.pop("single_score",None)
    raw = st.text_area("Feature vector", key="vector", height=220, on_change=lambda:st.session_state.pop("single_score",None))
    if st.button("Calculate prediction",type="primary"):
        try:
            txt=raw.strip()
            val=json.loads(txt) if txt.startswith("[") else [float(x) for x in (txt.split(",") if "," in txt else txt.split())]
            if not isinstance(val,list) or any(isinstance(v,bool) or not isinstance(v,(int,float)) for v in val):
                raise ValueError("Enter a numeric array.")
            st.session_state["single_score"]=float(predict_scores([val],model)[0])
        except Exception as e:
            st.session_state.pop("single_score",None)
            st.error(str(e))
    if "single_score" in st.session_state:
        p=st.session_state["single_score"]
        st.metric("Transaction score",f"{p:.2%}")
        st.progress(float(np.clip(p,0,1)))
        (st.success if p>=model["threshold"] else st.info)("Likely to transact (1)" if p>=model["threshold"] else "Unlikely to transact (0)")
        st.caption(f"Validation-selected threshold: {model['threshold']:.2%}. Scores are estimates, not guaranteed probabilities.")

elif page == "Batch scoring":
    st.title("Batch scoring")
    st.write("Upload a CSV containing var_0–var_199. ID_code is optional. Maximum 50,000 rows.")
    st.warning("Files uploaded to Streamlit are processed by its server. Use anonymized demonstration data only, not real customer records.")
    samples=pd.DataFrame([e["values"] for e in model["examples"]],columns=model["features"])
    samples.insert(0,"ID_code",["synthetic_low","synthetic_high"])
    st.download_button("Download sample CSV",samples.to_csv(index=False),"example_customers.csv","text/csv")
    upload=st.file_uploader("Customer data",type="csv")
    if upload is not None:
        try:
            if upload.size>100*1024*1024: raise ValueError("Maximum file size: 100 MB.")
            raw=upload.getvalue()
            header=next(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
            if len(set(header))!=len(header): raise ValueError("Duplicate CSV column names.")
            df=pd.read_csv(io.BytesIO(raw),nrows=50001)
            result=score_frame(df,model)
            a,b,c=st.columns(3); a.metric("Scored",len(result)); b.metric("Likely",int(result.predicted_target.sum()));c.metric("Unlikely",int((1-result.predicted_target).sum()))
            st.dataframe(result.head(100),hide_index=True,use_container_width=True)
            safe=result.copy()
            safe["ID_code"]=safe["ID_code"].map(lambda x: "'"+x if x.startswith(("=","+","-","@","\t","\r")) else x)
            st.download_button("Download all predictions",safe.to_csv(index=False),"transaction_predictions.csv","text/csv",type="primary")
        except Exception as e: st.error(f"Cannot score CSV: {e}")
else:
    st.title("Model comparison")
    table=pd.DataFrame([
      ("Gaussian Naive Bayes",.8876,.5805),("Binned Logistic (16)",.8851,.5667),("Binned Logistic (32)",.8816,.5608),
      ("Histogram Gradient Boosting",.8662,.5138),("Logistic Regression",.8565,.4993),("Balanced Logistic",.8561,.4982),("Prior baseline",.5,.1005)],
      columns=["Model","ROC-AUC","Average precision"])
    st.dataframe(table,hide_index=True,use_container_width=True)
    st.bar_chart(table.set_index("Model")[["ROC-AUC","Average precision"]])
    a,b=st.columns(2)
    with a:
        st.subheader("Test confusion matrix")
        st.table(pd.DataFrame([[33985,1995],[1767,2253]],index=["Actual 0","Actual 1"],columns=["Predicted 0","Predicted 1"]))
        st.caption("F1: 0.5450 • Average precision: 0.5755")
    with b:
        st.subheader("Methodology")
        st.write("128,000 training, 32,000 validation and 40,000 test records. Model selection used validation AP; the classification threshold was tuned on validation F1 only. Customer IDs and labels were excluded from inputs.")
        st.write("External and temporal validation, calibration, fairness assessment and operational review are required before real-world banking deployment.")
